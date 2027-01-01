"""Unit tests for LLM prompt/repair, GGUF VRAM sizing, and PipelineRunner."""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cli import run_cli
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from llm import translator as translator_mod
from llm.cache import build_film_cache_key
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    NO_KANA_PLAIN_GBNF,
    FormatRetryError,
    SourceContext,
    build_batch_messages,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    map_hymt_target_lang,
    parse_glossary,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_translation_json,
    resolve_glossary_entries,
)
from llm.translator import SubtitleTranslator
from llm.vram import DEFAULT_HYMT3_GEOMETRY, estimate_vram_mib, plan_llama_vram
from pipeline.runner import PipelineRunner


def test_prompt_v41_focus_schema_and_response_parser() -> None:
    cues = [
        {"id": 0, "text": "昨日は雨だったけど、", "continues_from_previous": False, "continues_into_next": True},
        {"id": 1, "text": "今日は晴れてよかったね。", "continues_from_previous": True, "continues_into_next": False},
        {"id": 2, "text": "ちんぽが気持ちいい。", "continues_from_previous": False, "continues_into_next": False},
    ]
    ctx = SourceContext(cues)
    msgs = build_batch_messages(ctx, [1], target_lang="简体中文", glossary="ちんぽ-肉棒")
    assert len(msgs) == 2
    assert "semantic_units" in msgs[1]["content"]
    assert '"role":"context_only"' in msgs[1]["content"]

    parsed = parse_translation_json(
        '<think>reasoning...</think>{"translations":[{"id":1,"text":"“男：今天放晴真好呢”"},{"id":2,"text":"肉棒好舒服"}]}',
        [1, 2],
    )
    assert parsed[1] == "今天放晴真好呢"
    assert parsed[2] == "肉棒好舒服"

    # Without response_format, models may wrap JSON in prose or fenced blocks.
    parsed_prose_fence = parse_translation_json(
        '以下是翻译结果：\n```json\n{"translations":[{"id":1,"text":"今天放晴了"}]}\n```\n已完成。',
        [1],
    )
    assert parsed_prose_fence == {1: "今天放晴了"}

    parsed_prose_inline = parse_translation_json(
        '说明 {保留原意}：{"translations":[{"id":1,"text":"今天放晴了"},{"id":2,"text":"好舒服"}]}（共2条）',
        [1, 2],
    )
    assert parsed_prose_inline == {1: "今天放晴了", 2: "好舒服"}

    with pytest.raises(FormatRetryError):
        parse_translation_json('{"translations":[{"id":99,"text":"越界"}]}', [1, 2])
    with pytest.raises(FormatRetryError):
        parse_translation_json('{"translations":[{"id":1,"text":"a"},{"id":1,"text":"b"}]}', [1, 2])
    with pytest.raises(FormatRetryError):
        parse_translation_json("not valid json at all", [1])
    # Multiple candidate JSON objects (e.g. example + real output) must trigger retry, not silently pick first.
    with pytest.raises(FormatRetryError, match="多个 JSON 译文候选"):
        parse_translation_json(
            '格式示例：{"translations":[{"id":1,"text":"示例"}]}\n\n'
            '```json\n{"translations":[{"id":1,"text":"真实译文"}]}\n```',
            [1],
        )
    # Non-string text values or non-object entries must be rejected instead of coerced via str().
    for bad_payload in (
        '{"translations":[{"id":1,"text":false}]}',
        '{"translations":[{"id":1,"text":123}]}',
        '{"translations":[{"id":1,"text":["a"]}]}',
        '{"translations":[{"id":1,"text":{"a":1}}]}',
        '{"translations":["oops"]}',
    ):
        with pytest.raises(FormatRetryError):
            parse_translation_json(bad_payload, [1])

    glossary = parse_glossary("ちんぽ-肉棒")
    assert check_cue_issues("ちんぽ", "阴茎", target_lang="简体中文", glossary_entries=glossary) == ["glossary"]
    assert check_cue_issues("ありがとう", "ありがとう", target_lang="简体中文", glossary_entries=glossary) == ["echo", "kana"]


def test_prompt_style_dynamic_terms_slash_glossary_and_cache_key() -> None:
    cues = [{"id": 0, "text": "おちんちんとマンコが気持ちいい。"}]
    ctx = SourceContext(cues)

    # Slash shorthand expands multiple Japanese sources to one target term.
    multi = parse_glossary("田中/タナカ-Tanaka\nちんぽ／チンポ -> 大雕")
    assert [(e.source, e.target) for e in multi] == [
        ("田中", "Tanaka"),
        ("タナカ", "Tanaka"),
        ("ちんぽ", "大雕"),
        ("チンポ", "大雕"),
    ]

    # Auto body-term roots expand only for Chinese targets, and explicit overrides mask shorter roots.
    zh_entries = resolve_glossary_entries(
        "おちんちん-小鸡鸡",
        target_lang="简体中文",
        term_male="肉棒",
        term_female="小穴",
    )
    assert any(e.source == "マンコ" and e.target == "小穴" and e.is_auto for e in zh_entries)
    assert any(e.source == "ちんこ" and e.target == "肉棒" and e.is_auto for e in zh_entries)
    assert any(e.source == "チンコ" and e.target == "肉棒" and e.is_auto for e in zh_entries)
    assert check_cue_issues(
        "俺のちんこすごい", "我的那里好厉害", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    assert check_cue_issues(
        "俺のちんこすごい", "我的肉棒好厉害", target_lang="简体中文", glossary_entries=zh_entries
    ) == []
    # Common non-sexual words containing ちんこ/チンコ must not false-match auto body terms.
    from llm.prompt import _match_glossary_entries

    for normal_ja, normal_zh in (
        ("パチンコ店に行く", "去弹珠店"),
        ("ガチンコ勝負", "认真较量"),
        ("ぱちんこ", "弹珠机"),
        ("がちんこ", "来真的"),
    ):
        assert _match_glossary_entries(normal_ja, zh_entries) == []
        assert check_cue_issues(normal_ja, normal_zh, target_lang="简体中文", glossary_entries=zh_entries) == []
    assert check_cue_issues(
        "パチンコ帰りにチンコ出す", "从弹珠店回来掏出那里", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    custom_pachinko = resolve_glossary_entries("パチンコ-弹珠机", target_lang="简体中文", term_male="肉棒")
    assert check_cue_issues(
        "パチンコ店に行く", "去游戏厅", target_lang="简体中文", glossary_entries=custom_pachinko
    ) == ["glossary"]
    assert check_cue_issues(
        "おちんちんが気持ちいい", "小鸡鸡好舒服", target_lang="简体中文", glossary_entries=zh_entries
    ) == []
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和阴道", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和小穴", target_lang="简体中文", glossary_entries=zh_entries
    ) == []

    en_entries = resolve_glossary_entries(
        "田中-Tanaka", target_lang="English", term_male="肉棒", term_female="小穴"
    )
    assert [(e.source, e.target) for e in en_entries] == [("田中", "Tanaka")]

    # Empty body terms omit the hardcoded Chinese wording note entirely.
    msgs_bare = build_batch_messages(
        ctx, [0], target_lang="简体中文", term_male="", term_female=""
    )
    assert "性器官" not in msgs_bare[0]["content"]
    assert "如实表达" in msgs_bare[0]["content"]

    # Non-empty style relaxes tone lock in system prompt and appends gentle user instruction.
    msgs_styled = build_batch_messages(
        ctx,
        [0],
        target_lang="简体中文",
        style="亲密对白直白撩人",
        term_male="肉棒",
        term_female="",
    )
    assert "如实表达" not in msgs_styled[0]["content"]
    assert "中文默认用词为「肉棒」" in msgs_styled[0]["content"]
    assert "小穴" not in msgs_styled[0]["content"]
    assert "注意翻译的风格符合【亲密对白直白撩人】，日常普通对白保持自然通顺。" in msgs_styled[1]["content"]

    # Cache keys isolate style & Chinese body terms, while ignoring hidden Chinese terms for English.
    base_kw = dict(backend="llamacpp", model_id="m", glossary="")
    k_zh_a = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_b = build_film_cache_key(cues, target_lang="简体中文", style="色气", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_c = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="", term_female="小穴", **base_kw)
    assert len({k_zh_a, k_zh_b, k_zh_c}) == 3

    k_en_a = build_film_cache_key(cues, target_lang="English", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_en_b = build_film_cache_key(cues, target_lang="English", style="", term_male="别的", term_female="", **base_kw)
    assert k_en_a == k_en_b


def test_translator_narrows_truncated_batches_and_repairs_kana(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "llm_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)
    snap = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )

    def _extract_req_ids(messages: list[dict[str, str]]) -> list[int]:
        m = re.search(r"requested_ids\s*=\s*(\[[^\]]*\])", messages[1]["content"])
        assert m is not None
        return [int(x) for x in json.loads(m.group(1))]

    cues = [{"id": i, "text": f"台詞テスト{i}です。"} for i in range(4)]
    calls: list[list[int]] = []

    def _fake_openai(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        calls.append(list(ids))
        if len(ids) > 2:
            raise translator_mod.ResponseTruncatedError("truncated")
        items = []
        for idx in ids:
            # Inject residual kana on cue 1 during first pass; fix it on repair pass.
            if idx == 1 and len([c for c in calls if 1 in c]) == 1:
                items.append({"id": idx, "text": "これは残留かな"})
            else:
                items.append({"id": idx, "text": f"测试台词 {idx}"})
        return json.dumps({"translations": items}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fake_openai)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    out = translator.translate_cues(cues, snap)
    assert out == ["测试台词 0", "测试台词 1", "测试台词 2", "测试台词 3"]
    # Truncated multi-cue batch bisects immediately without repeating the same batch.
    assert calls[:3] == [[0, 1, 2, 3], [0, 1], [2, 3]]

    # HTTPStatusError (e.g., 401 auth failure) must propagate immediately without bisecting into TRANSLATION_FAILED.
    import httpx
    from core.errors import classify_job_error

    auth_calls = 0

    def _fail_401(*_a: Any, **_kw: Any) -> str:
        nonlocal auth_calls
        auth_calls += 1
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        resp = httpx.Response(401, request=req, text="invalid key")
        raise httpx.HTTPStatusError("401", request=req, response=resp)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fail_401)
    fresh_cues = [{"id": i, "text": f"新しい台詞{i}"} for i in range(4)]
    with pytest.raises(httpx.HTTPStatusError) as exc_401:
        translator.translate_cues(fresh_cues, snap)
    assert auth_calls == 1
    assert classify_job_error(exc_401.value)[0] == "API_AUTH_ERROR"

    # Stage 1 repair TRANSLATION_FAILED on 1 suspect cue must soft-skip to Stage 2 instead of aborting.
    def _stage1_fails_stage2_recovers(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        user_msg = messages[1]["content"]
        if "严禁输出任何日文" in user_msg:
            return json.dumps({"translations": [{"id": i, "text": "修复成功"} for i in ids]}, ensure_ascii=False)
        if "复译要求" in user_msg:
            return '{"translations":[]}'
        return json.dumps(
            {"translations": [{"id": i, "text": "これは残留かな" if i == 0 else "正常译文"} for i in ids]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(translator_mod, "call_openai_chat", _stage1_fails_stage2_recovers)
    repair_cues = [{"id": 0, "text": "修復テスト0"}, {"id": 1, "text": "修復テスト1"}]
    repaired_out = translator.translate_cues(repair_cues, snap)
    assert repaired_out == ["修复成功", "正常译文"]

    # Single-cue truncation drops the full-film prefix immediately on attempt 1.
    single_has_prefix: list[bool] = []

    def _single_shrinks_context(messages: list[dict[str, str]], **_kw: Any) -> str:
        ids = _extract_req_ids(messages)
        has_prefix = "【全片字幕 JSON】" in messages[1]["content"]
        single_has_prefix.append(has_prefix)
        if has_prefix:
            raise translator_mod.ResponseTruncatedError("truncated")
        return json.dumps({"translations": [{"id": ids[0], "text": "单句缩减上下文成功"}]}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _single_shrinks_context)
    out_single = translator.translate_cues([{"id": 0, "text": "単文テスト"}], snap)
    assert out_single == ["单句缩减上下文成功"]
    assert single_has_prefix == [True, False]


def test_openai_chat_transport_endpoints_payload_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx
    from core.errors import AppError
    import llm.transport as transport_mod

    assert (
        transport_mod._resolve_openai_endpoint("https://openrouter.ai/api/v1", "chat/completions")
        == "https://openrouter.ai/api/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://api.deepseek.com", "chat/completions")
        == "https://api.deepseek.com/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://ark.cn-beijing.volces.com/api/v3", "chat/completions")
        == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://open.bigmodel.cn/api/paas/v4", "models")
        == "https://open.bigmodel.cn/api/paas/v4/models"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://proxy.example/v1/chat/completions", "chat/completions")
        == "https://proxy.example/v1/chat/completions"
    )

    with pytest.raises(transport_mod.ResponseTruncatedError, match="API 输出达到长度上限被截断"):
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
        )
    with pytest.raises(transport_mod.ResponseTruncatedError, match="思考与输出总长度达到上限被截断"):
        transport_mod._extract_chat_completion_text(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"reasoning_content": "thinking...", "content": ""},
                    }
                ]
            }
        )
    with pytest.raises(AppError) as refusal_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "stop", "message": {"refusal": "policy blocked"}}]}
        )
    assert refusal_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(AppError) as filter_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
        )
    assert filter_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(httpx.RemoteProtocolError):
        transport_mod._extract_chat_completion_text({"error": {"code": 502, "message": "upstream bad gateway"}})
    with pytest.raises(AppError) as embedded_policy_exc:
        transport_mod._extract_chat_completion_text({"error": {"code": 400, "message": "blocked by content_policy"}})
    assert embedded_policy_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(AppError) as embedded_secret_exc:
        transport_mod._extract_chat_completion_text(
            {
                "error": {
                    "code": 401,
                    "message": "Invalid key sk-proj-9999888877776666 / custom-embedded-secret",
                }
            },
            extra_secrets=("custom-embedded-secret",),
        )
    assert "9999888877776666" not in embedded_secret_exc.value.user_message
    assert "custom-embedded-secret" not in embedded_secret_exc.value.user_message

    # Retired API parameter keys are silently pruned from existing config.json on reload.
    ws = WorkspacePaths(tmp_path / "chat_transport_ws")
    ws.ensure_runtime_dirs()
    ws.config_file.write_text(
        json.dumps(
            {
                "TRANSLATION_BACKEND": "openai",
                "API_KEY": "sk-test-key",
                "OPENAI_COMPATIBILITY_BASE_URL": "https://api.openai.com/v1",
                "LLM_MODEL_NAME": "gpt-6-luna",
                "LLM_TEMPERATURE": "0.6",
                "TRANSLATION_MAX_TOKENS": "32768",
                "LLM_STRUCTURED_OUTPUT": "json_object",
            }
        ),
        encoding="utf-8",
    )
    snap = SettingsManager(ws).current()
    pruned_disk = json.loads(ws.config_file.read_text(encoding="utf-8"))
    for retired in ("LLM_TEMPERATURE", "TRANSLATION_MAX_TOKENS", "LLM_STRUCTURED_OUTPUT"):
        assert retired not in pruned_disk

    seen_reqs: list[tuple[str, dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_reqs.append((str(req.url), body))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"translations":[{"id":0,"text":"你好"}]}'},
                    }
                ]
            },
        )

    monkeypatch.setattr(
        transport_mod,
        "build_async_http_client",
        lambda *_a, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    out = transport_mod.call_openai_chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        snapshot=snap,
    )
    assert out == '{"translations":[{"id":0,"text":"你好"}]}'
    assert len(seen_reqs) == 1
    url, first_body = seen_reqs[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert set(first_body.keys()) == {"model", "messages"}
    assert first_body["model"] == "gpt-6-luna"

    # classify_job_error surfaces upstream JSON error.message / redacted plain text instead of MDN URL.
    from core.errors import classify_job_error

    req_400 = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp_json_400 = httpx.Response(
        400,
        request=req_400,
        json={"error": {"message": "Unsupported model configuration for gpt-6-luna", "type": "invalid_request_error"}},
    )
    err_json_400 = httpx.HTTPStatusError(
        "Client error '400 Bad Request' for url 'https://api.openai.com/v1/chat/completions' "
        "For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/400",
        request=req_400,
        response=resp_json_400,
    )
    code_400, msg_400 = classify_job_error(err_json_400)
    assert code_400 == "API_HTTP_ERROR"
    assert "Unsupported model configuration for gpt-6-luna" in msg_400
    assert "developer.mozilla.org" not in msg_400

    resp_cred_400 = httpx.Response(
        400,
        request=httpx.Request(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": "Bearer custom-secret-token-99"},
        ),
        text=(
            "upstream via http://alice:secret123@proxy.local:8080/v1?api_key=qsec456 "
            "rejected Bearer bear789 / sk-proj-1234567890abcdef / custom-secret-token-99"
        ),
    )
    _, msg_cred = classify_job_error(
        httpx.HTTPStatusError("400", request=resp_cred_400.request, response=resp_cred_400)
    )
    for leaked in ("secret123", "qsec456", "bear789", "1234567890abcdef", "custom-secret-token-99"):
        assert leaked not in msg_cred
    assert "http://***@proxy.local:8080/v1?api_key=***" in msg_cred

    # Unknown JSON bodies (e.g. echoed request payloads) or truncated/malformed JSON must not be dumped raw.
    resp_echo_json = httpx.Response(
        400,
        request=req_400,
        json={"echo": {"authorization": "Bearer leaked-echo-key", "body": {"messages": []}}},
    )
    _, msg_echo = classify_job_error(httpx.HTTPStatusError("400", request=req_400, response=resp_echo_json))
    assert "leaked-echo-key" not in msg_echo
    assert "400 Bad Request" in msg_echo

    resp_broken_json = httpx.Response(
        400,
        request=req_400,
        text='{"echo": "private subtitle cue text truncated...',
    )
    _, msg_broken_json = classify_job_error(
        httpx.HTTPStatusError("400", request=req_400, response=resp_broken_json)
    )
    assert "private subtitle cue" not in msg_broken_json
    assert "400 Bad Request" in msg_broken_json

    resp_html_502 = httpx.Response(
        502,
        request=req_400,
        text="<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
    )
    _, msg_html = classify_job_error(httpx.HTTPStatusError("502", request=req_400, response=resp_html_502))
    assert "502 Bad Gateway" in msg_html
    assert "<html>" not in msg_html

    # fetch_available_models also surfaces upstream JSON error details, while redacting 401 bodies.
    monkeypatch.setattr(
        transport_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    400,
                    request=r,
                    json={"error": {"message": "Invalid organization header"}},
                )
            )
        ),
    )
    with pytest.raises(AppError) as fetch_err:
        transport_mod.fetch_available_models(snap)
    assert fetch_err.value.code == "MODELS_FETCH_FAILED"
    assert "Invalid organization header" in fetch_err.value.user_message
    assert "developer.mozilla.org" not in fetch_err.value.user_message

    monkeypatch.setattr(
        transport_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    401,
                    request=r,
                    json={"error": {"message": "Incorrect API key provided: sk-test-key"}},
                )
            )
        ),
    )
    with pytest.raises(AppError) as fetch_401:
        transport_mod.fetch_available_models(snap)
    assert fetch_401.value.code == "MODELS_FETCH_FAILED"
    assert "sk-test-key" not in fetch_401.value.user_message
    assert "鉴权失败" in fetch_401.value.user_message


def test_vram_planner_adapts_slots_to_8gb_and_16gb_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.gpu import GpuDeviceInfo
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vram_ws")
    mgr = SettingsManager(ws)
    snap = mgr.current()
    est_4_slot = estimate_vram_mib(DEFAULT_HYMT3_GEOMETRY, 4, 2048)
    assert 5600 < est_4_slot < 6000

    monkeypatch.setattr(
        vram_mod,
        "probe_gpus",
        lambda _s=None: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7600, used_mb=588)],
    )
    plan_8g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g.ctx_per_slot == 2048 and 4 <= plan_8g.parallel <= 6

    # Pure single-cue mode (batch_size=1) uses 1024 ctx/slot and fits up to 8 slots on 8 GB.
    snap_single = snap.with_overrides(LOCAL_TRANSLATION_BATCH_SIZE=1)
    plan_8g_single = plan_llama_vram(tmp_path / "missing.gguf", snap_single)
    assert plan_8g_single.ctx_per_slot == 1024 and plan_8g_single.parallel == 8

    # Tight free VRAM smoothly scales down to fewer slots without OOM.
    monkeypatch.setattr(
        vram_mod,
        "probe_gpus",
        lambda _s=None: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=6200, used_mb=1988)],
    )
    plan_8g_tight = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g_tight.ctx_per_slot == 2048 and 1 <= plan_8g_tight.parallel < plan_8g.parallel

    monkeypatch.setattr(
        vram_mod,
        "probe_gpus",
        lambda _s=None: [GpuDeviceInfo(index=0, name="RTX 4080", total_mb=16376, free_mb=15200, used_mb=1176)],
    )
    plan_16g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_16g.parallel == 8 and plan_16g.ctx_per_slot == 2048


def test_pipeline_runner_end_to_end_and_failed_audio_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "pipe_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4-data")

    def _fake_extract(_v: Path, out_wav: Path, **_kw: Any) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    import pipeline.runner as runner_mod

    from core.media import MediaProbeInfo

    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=3.0))
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    # 1. Simulate ASR failure: extracted WAV must remain in tmp/jobs/<id>/audio/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    jid = ids[0]
    res_fail = runner.execute_job(jid)
    assert res_fail is not None and res_fail.status == "failed"
    assert res_fail.error_code == "OUT_OF_MEMORY"
    assert any((ws.jobs_tmp_dir / jid / "audio").glob("*.wav"))

    # 2. Retry with mocked ASR + translation: succeeds, writes SRT & outputs/, cleans tmp/jobs/<id>/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.2, "speaker": "S01", "text": "こんにちは。"}],
    )
    monkeypatch.setattr(
        runner.translator,
        "translate_cues",
        lambda *_a, **_kw: ["你好。"],
    )
    store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=2)
    res_ok = runner.execute_job(jid)
    assert res_ok is not None and res_ok.status == "done" and res_ok.cue_count == 1
    rec_after, _, _, _ = store.get_job(jid)
    assert rec_after is not None and isinstance(rec_after["duration_s"], float) and rec_after["duration_s"] >= 0.0
    assert (tmp_path / "sample-a.srt").is_file()
    assert "你好" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert not (ws.jobs_tmp_dir / jid).exists()
    assert (ws.outputs_dir / jid / "latest.json").is_file()
    store.close()


def test_local_translator_adapts_sampling_and_budget_on_single_cue_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_retry_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})

    cues = [{"id": 0, "text": "とても長いテスト台詞です。" * 4}]
    seen_calls: list[dict[str, Any]] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        max_tokens: int,
        temperature: float = 0.7,
        repeat_penalty: float = 1.05,
        **_kw: Any,
    ) -> str:
        assert len(messages) == 1 and messages[0]["role"] == "user"
        seen_calls.append(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "repeat_penalty": repeat_penalty,
                "grammar": grammar,
                "user_len": len(messages[0]["content"]),
            }
        )
        if len(seen_calls) == 1:
            raise translator_mod.ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
        return "这是一句很长的测试台词。"

    fake_plan = LlamaVramPlan(
        ctx_per_slot=2048,
        parallel=1,
        total_ctx=2048,
        estimated_vram_mib=5500.0,
    )
    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19999",
        model_path=tmp_path / "fake.gguf",
        plan=fake_plan,
    )

    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)

    out = translator.translate_cues(cues, snap)
    assert out == ["这是一句很长的测试台词。"]
    assert len(shutdown_calls) == 1
    assert len(seen_calls) == 2
    assert seen_calls[0]["temperature"] == pytest.approx(0.7)
    assert seen_calls[0]["repeat_penalty"] == pytest.approx(1.05)
    assert seen_calls[1]["temperature"] < seen_calls[0]["temperature"]
    assert seen_calls[1]["repeat_penalty"] > seen_calls[0]["repeat_penalty"]
    assert seen_calls[1]["max_tokens"] > seen_calls[0]["max_tokens"]
    assert seen_calls[1]["max_tokens"] <= 2048 - 256


def test_local_native_delimiters_fallback_and_stage2_plain_gbnf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    assert map_hymt_target_lang("简体中文") == ("中文", True)
    assert map_hymt_target_lang("繁體中文") == ("繁体中文", True)
    assert map_hymt_target_lang("English") == ("English", False)

    cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "先輩、おはようございます。"},
        {"id": 1, "start": 2.1, "end": 4.0, "text": "こんにちは。"},
        {"id": 2, "start": 4.2, "end": 6.0, "text": "— 行こう！\n— 待って！"},
    ]
    gloss = resolve_glossary_entries("先輩-学长\n部長-部长", target_lang="简体中文")
    delim_msgs = build_local_delimiter_messages(
        cues, [0, 1, 2], target_lang="简体中文", glossary_entries=gloss, style="轻松自然"
    )
    assert len(delim_msgs) == 1 and delim_msgs[0]["role"] == "user"
    assert "先輩 翻译成 学长" in delim_msgs[0]["content"]
    assert "部長 翻译成 部长" not in delim_msgs[0]["content"]  # Per-batch filtered
    assert "严格符合【轻松自然】" in delim_msgs[0]["content"]
    assert "两行 `— `" in delim_msgs[0]["content"]
    assert parse_local_delimiter_reply(
        f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。\n{LOCAL_BATCH_DELIMITER}\n— 走吧！\n— 等等！",
        [0, 1, 2],
    ) == {0: "学长，早上好。", 1: "你好。", 2: "— 走吧！\n— 等等！"}

    single_msgs = build_local_single_messages(cues, 1, target_lang="简体中文", glossary_entries=gloss)
    assert len(single_msgs) == 1 and "【上下文对白】" in single_msgs[0]["content"]
    assert parse_local_single_reply("<think>x</think>【待翻译台词】\n你好。") == "你好。"

    # End-to-end local native flow: delimiter count mismatch falls back to single-cue,
    # and residual kana triggers Stage 1 -> Stage 2 plain-text no-kana GBNF.
    ws = WorkspacePaths(tmp_path / "local_delim_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp", "TRANSLATION_CUSTOM_GLOSSARY": "先輩-学长"})

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19997",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(2048, 2, 4096, 5600.0),
    )
    seen_grammars: list[str] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        **_kw: Any,
    ) -> str:
        seen_grammars.append(grammar)
        content = messages[0]["content"]
        # First call is Delimiters batch: simulate a 2-segment mismatch instead of 3.
        if LOCAL_BATCH_DELIMITER in content:
            return f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。"
        if "【待翻译台词】\n先輩、おはようございます。" in content:
            return "学长，早上好。"
        if "【待翻译台词】\nこんにちは。" in content:
            # Stage 2 GBNF fixes the stubborn kana echo.
            return "你好。" if grammar == NO_KANA_PLAIN_GBNF else "こんにちは。"
        return "— 走吧！\n— 等等！"

    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: True)

    out = translator.translate_cues(cues, snap)
    assert out == ["学长，早上好。", "你好。", "— 走吧！\n— 等等！"]
    assert NO_KANA_PLAIN_GBNF in seen_grammars

    # Local and OpenAI cache keys stay isolated by their respective prompt versions.
    k_local = build_film_cache_key(cues, backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k_api = build_film_cache_key(cues, backend="openai", model_id="m", target_lang="简体中文", glossary="")
    assert k_local != k_api

    # Scene-gap batching splits across long pauses (e.g. >15s) while keeping API batches unsplit.
    gap_cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "scene1-a"},
        {"id": 1, "start": 3.0, "end": 5.0, "text": "scene1-b"},
        {"id": 2, "start": 65.0, "end": 67.0, "text": "scene2-a"},
        {"id": 3, "start": 68.0, "end": 70.0, "text": "scene2-b"},
    ]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200, max_gap_s=15.0
    ) == [[0, 1], [2, 3]]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200
    ) == [[0, 1, 2, 3]]


def test_local_translator_unloads_llama_server_even_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_unload_err_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})
    cues = [{"id": 0, "text": "テストです。"}]

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19998",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(4096, 1, 4096, 5500.0),
    )
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)
    monkeypatch.setattr(
        translator_mod,
        "call_llamacpp_chat",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        translator.translate_cues(cues, snap)
    assert len(shutdown_calls) == 1


def test_empty_translation_reply_terminates_without_unbounded_recursion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "empty_reply_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )
    cues = [{"id": 0, "text": "こんにちは"}, {"id": 1, "text": "ありがとう"}]
    call_count = 0

    def _always_empty(*_a: Any, **_kw: Any) -> str:
        nonlocal call_count
        call_count += 1
        assert call_count <= 20, "unbounded empty translation retry loop"
        return '{"translations":[]}'

    monkeypatch.setattr(translator_mod, "call_openai_chat", _always_empty)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    with pytest.raises(AppError) as exc_info:
        translator.translate_cues(cues, snap)
    assert exc_info.value.code == "TRANSLATION_FAILED"
    assert call_count <= 10


def test_cache_model_identity_and_continuation_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.hub import repo_dir_slug

    ws = WorkspacePaths(tmp_path / "id_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)

    gguf_a = tmp_path / "model-a.gguf"
    gguf_b = tmp_path / "model-b.gguf"
    gguf_a.write_bytes(b"aaa")
    gguf_b.write_bytes(b"bbbbbb")
    snap_a = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": str(gguf_a)})
    snap_b = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": str(gguf_b)})
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_a) != translator_mod._cache_model_identity(ws, "llamacpp", snap_b)

    # Default-location GGUF replacement (even identical byte length) invalidates cache identity.
    snap_def = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": ""})
    def_dir = ws.models_dir / repo_dir_slug(str(snap_def.get("LOCAL_TRANSLATION_MODEL_REPO")))
    def_dir.mkdir(parents=True, exist_ok=True)
    def_file = def_dir / str(snap_def.get("LOCAL_TRANSLATION_MODEL_FILE"))
    def_file.write_bytes(b"weights-v1")
    id_def1 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    def_file.write_bytes(b"weights-v2")
    id_def2 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    assert id_def1 != id_def2

    # Relative explicit path resolves against workspace root regardless of current working directory.
    rel_file = ws.root / "custom.gguf"
    rel_file.write_bytes(b"rel-v1")
    snap_rel = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LOCAL_TRANSLATION_GGUF_PATH": "custom.gguf"})
    id_rel_root = translator_mod._cache_model_identity(ws, "llamacpp", snap_rel)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) == id_rel_root
    rel_file.write_bytes(b"rel-v2")
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) != id_rel_root

    snap_api1 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://user:secret@a.example/v1?token=xyz",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    snap_api2 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://b.example/v1",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    id_api1 = translator_mod._cache_model_identity(ws, "openai", snap_api1)
    id_api2 = translator_mod._cache_model_identity(ws, "openai", snap_api2)
    assert id_api1 != id_api2
    assert "secret" not in id_api1 and "xyz" not in id_api1

    base_kw = dict(backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k1 = build_film_cache_key([{"text": "今日は"}], **base_kw)
    k2 = build_film_cache_key([{"text": "今日は", "continues_into_next": True}], **base_kw)
    assert k1 != k2


def test_runner_marks_job_failed_when_log_init_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pipeline import runner as runner_mod

    ws = WorkspacePaths(tmp_path / "log_err_ws")
    ws.ensure_runtime_dirs()
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    try:
        ids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=video, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        monkeypatch.setattr(
            runner_mod,
            "_create_job_logger",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cannot open log")),
        )
        runner = PipelineRunner(ws, settings, store)
        res = runner.execute_job(ids[0])
        assert res is not None and res.status == "failed"
        rec, _, _, _ = store.get_job(ids[0])
        assert rec is not None and rec["status"] == "failed"
    finally:
        store.close()


def test_publish_policy_protects_mid_queue_files_and_multitrack_a0_wav(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.runner as runner_mod
    from core.media import AudioStreamInfo, MediaProbeInfo

    ws = WorkspacePaths(tmp_path / "policy_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Mid-queue file creation with `on_exists=skip` preserves disk file + archive and marks export_failed.
    src_a = tmp_path / "sample-a.srt"
    src_a.write_text("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_skip, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    # User creates `sample-a.zh.srt` AFTER submission while job is still queued.
    user_mid = tmp_path / "sample-a.zh.srt"
    user_mid.write_text("用户手工修改版\n", encoding="utf-8")
    res_skip = runner.execute_job(ids_skip[0])
    assert res_skip is not None and res_skip.status == "export_failed"
    assert user_mid.read_text(encoding="utf-8") == "用户手工修改版\n"
    rec_skip, _, _, _ = store.get_job(ids_skip[0])
    assert rec_skip is not None and Path(rec_skip["generation_dir"]).is_dir()

    # 2. Mid-queue file creation with `on_exists=rename` bumps `.1.srt` -> `.2.srt` and updates DB output_path.
    ids_ren, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-a.zh.1.srt"),
                on_exists="rename",
            )
        ]
    )
    user_mid_1 = tmp_path / "sample-a.zh.1.srt"
    user_mid_1.write_text("排队期间新增1\n", encoding="utf-8")
    res_ren = runner.execute_job(ids_ren[0])
    assert res_ren is not None and res_ren.status == "done"
    assert user_mid_1.read_text(encoding="utf-8") == "排队期间新增1\n"
    assert Path(res_ren.srt_path).name == "sample-a.zh.2.srt"
    assert (tmp_path / "sample-a.zh.2.srt").is_file()
    rec_ren, _, _, _ = store.get_job(ids_ren[0])
    assert rec_ren is not None and Path(rec_ren["output_path"]).name == "sample-a.zh.2.srt"

    # 3. Multi-track video selecting ordinal 0 uses `.a0.wav`, never reusing legacy `{media_fp}.wav`.
    video = tmp_path / "sample-multi.mkv"
    video.write_bytes(b"fake-multitrack")
    extracted_wavs: list[Path] = []

    s0 = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", is_default=False)
    s1 = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", is_default=True)
    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(3.0, (s0, s1), s0))

    def _fake_extract_multi(_v: Path, out_wav: Path, **kw: Any) -> Path:
        extracted_wavs.append(out_wav)
        assert kw.get("audio_stream_ordinal") == 0
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_multi)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.0, "speaker": "S01", "text": "テスト"}],
    )
    ids_m, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    # Pre-seed legacy un-indexed WAV in job audio dir to prove it is NOT reused for multitrack ordinal 0.
    legacy_wav = ws.jobs_tmp_dir / ids_m[0] / "audio" / f"{runner_mod.compute_media_fingerprint(video)}.wav"
    legacy_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(legacy_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.ones(16000 * 3, dtype=np.int16).tobytes())
    res_m = runner.execute_job(ids_m[0])
    assert res_m is not None and res_m.status == "done"
    assert len(extracted_wavs) == 1 and extracted_wavs[0].name.endswith(".a0.wav")
    store.close()

    # 4. CLI batch input protection: `sample-x.ja.srt` + `sample-x.srt` never overwrites `sample-x.srt`.
    cli_ws = WorkspacePaths(tmp_path / "cli_protect_ws")
    ja_in = tmp_path / "sample-x.ja.srt"
    plain_in = tmp_path / "sample-x.srt"
    ja_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n一番。\n", encoding="utf-8")
    plain_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n二番。\n", encoding="utf-8")
    # Under overwrite, batch output collision (both resolve to sample-x.zh.srt) aborts cleanly without touching sample-x.srt.
    assert run_cli(["run", str(ja_in), str(plain_in), "--mode", "zh", "--on-exists", "overwrite"], paths=cli_ws) == 2
    assert plain_in.read_text(encoding="utf-8").endswith("二番。\n")


def test_audit_round2_reserved_rename_retry_conflict_concurrent_reexport_and_sticky_export_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import concurrent.futures

    from core.errors import OutputConflictError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "audit2_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # P0-1: Mid-queue rename skips another active job's reserved output path (`sample-r.zh.1.srt` -> `.2.srt`).
    srt_a = tmp_path / "sample-r.srt"
    srt_a.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文A\n", encoding="utf-8")
    srt_b = tmp_path / "sample-r2.srt"
    srt_b.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文B\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_ab, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="rename",
            ),
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-r.zh.1.srt"),
                on_exists="overwrite",
            ),
        ]
    )
    # User creates `sample-r.zh.srt` mid-queue before task A runs.
    (tmp_path / "sample-r.zh.srt").write_text("用户新增\n", encoding="utf-8")
    res_a = runner.execute_job(ids_ab[0])
    assert res_a is not None and res_a.status == "done"
    assert Path(res_a.srt_path).name == "sample-r.zh.2.srt"
    res_b = runner.execute_job(ids_ab[1])
    assert res_b is not None and res_b.status == "done"
    assert Path(res_b.srt_path).name == "sample-r.zh.1.srt"
    assert "译:原文A" in (tmp_path / "sample-r.zh.2.srt").read_text(encoding="utf-8")
    assert "译:原文B" in (tmp_path / "sample-r.zh.1.srt").read_text(encoding="utf-8")

    # P0-2: prepare_retry validates the newly computed output path after target_lang changes.
    srt_lang = tmp_path / "sample-lang.srt"
    srt_lang.write_text("1\n00:00:00,500 --> 00:00:02,000\nテスト\n", encoding="utf-8")
    ids_l1, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_lang,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    started_l1 = store.start_run(ids_l1[0])
    assert started_l1 is not None
    store.finish_run(ids_l1[0], str(started_l1["run_id"]), status="failed", error_code="ERR", error_message="fail")
    # Active job B reserves `sample-lang.en.srt`.
    store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="English",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-lang.en.srt"),
            )
        ]
    )
    with pytest.raises(OutputConflictError):
        store.prepare_retry(ids_l1[0], backend="llamacpp", target_lang="English", max_workers=2)

    # P1-1: Repeated export recovery failures keep `export_failed`, archive protection, and zero duplicate translation.
    translate_calls = 0

    def _counting_translate(cues: list[dict[str, Any]], *_a: Any, **_kw: Any) -> list[str]:
        nonlocal translate_calls
        translate_calls += 1
        return [f"译:{c['text']}" for c in cues]

    monkeypatch.setattr(runner.translator, "translate_cues", _counting_translate)
    srt_stick = tmp_path / "sample-stick.srt"
    srt_stick.write_text("1\n00:00:00,500 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    ids_st, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_stick,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    blocker = tmp_path / "sample-stick.zh.srt"
    blocker.write_text("阻塞文件\n", encoding="utf-8")
    r1 = runner.execute_job(ids_st[0])
    assert r1 is not None and r1.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Retry #1 while blocker still exists -> stays `export_failed`, preserves archive, does NOT re-translate.
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r2 = runner.execute_job(ids_st[0])
    assert r2 is not None and r2.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Remove blocker and retry #2 -> recovers cleanly from archive, still 1 total translation call!
    blocker.unlink()
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r3 = runner.execute_job(ids_st[0])
    assert r3 is not None and r3.status == "done" and translate_calls == 1
    assert "译:こんにちは" in blocker.read_text(encoding="utf-8")

    # P0-3: Concurrent re-exports to the same target filename use unique temp files and never cross-write.
    pub1 = publish_job_outputs(
        ws,
        job_id="conc-a",
        run_id="r1",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-a.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "A"}],
        translations=["字幕内容ALPHA"],
        run_log_path=None,
    )
    pub2 = publish_job_outputs(
        ws,
        job_id="conc-b",
        run_id="r2",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-b.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "B"}],
        translations=["字幕内容BETA"],
        run_log_path=None,
    )
    conc_dir = tmp_path / "conc_out"
    conc_dir.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(reexport_from_generation, pub1.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        f2 = pool.submit(reexport_from_generation, pub2.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        p_out1, _ = f1.result()
        p_out2, _ = f2.result()
    assert p_out1 != p_out2
    contents = {p_out1.read_text(encoding="utf-8").strip().splitlines()[-1], p_out2.read_text(encoding="utf-8").strip().splitlines()[-1]}
    assert contents == {"字幕内容ALPHA", "字幕内容BETA"}
    store.close()


def test_vulkan_vram_planner_server_flags_and_cli_doctor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    import types

    from core.gpu import discovery as gpu_mod
    from core import llama_runtime as rt_mod
    from core.errors import AppError, FatalCudaError
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    import llm.local_server as ls_mod
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vk_llm_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap = settings.current()

    # 1. VRAM planner on 8 GB and 16 GB AMD Vulkan GPUs does not double-tax WDDM Budget.
    amd_8g = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7600",
        total_mb=7949,
        free_mb=6200,
        used_mb=1749,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(gpu_mod, "probe_nvidia_gpus", lambda: [])
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [amd_8g])
    plan_vk8 = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_vk8.ctx_per_slot == 2048 and 2 <= plan_vk8.parallel <= 5

    amd_16g = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7800 XT",
        total_mb=16368,
        free_mb=14500,
        used_mb=1868,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [amd_16g])
    plan_vk16 = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_vk16.parallel == 8 and plan_vk16.ctx_per_slot == 2048
    plan_vk16_manual = plan_llama_vram(tmp_path / "missing.gguf", snap.with_overrides(LOCAL_TRANSLATION_PARALLEL=16))
    assert plan_vk16_manual.parallel == 16 and plan_vk16_manual.ctx_per_slot == 2048
    assert snap.with_overrides(LOCAL_TRANSLATION_PARALLEL=17).get("LOCAL_TRANSLATION_PARALLEL") == 16

    amd_tight = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7600",
        total_mb=8192,
        free_mb=4600,
        used_mb=3592,
        backend="vulkan",
        vendor="amd",
    )
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [amd_tight])
    with pytest.raises(AppError, match="可用显存不足") as exc_oom:
        plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert exc_oom.value.code == "OUT_OF_MEMORY"

    # Explicit `device=` bypasses redundant DXGI/nvidia-smi probing and uses the passed GPU directly.
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [])
    plan_direct = plan_llama_vram(tmp_path / "missing.gguf", snap, device=amd_16g)
    assert plan_direct.parallel == 8 and plan_direct.ctx_per_slot == 2048

    # 2. LlamaServerManager uses live discrete GPU probing (ignoring stale meta indices):
    #    - 1 eligible AMD dGPU (even when another non-AMD dGPU like Intel Arc occupies Vulkan0)
    #      -> ALWAYS passes `-fa on -sm none -dev Vulkan1` AND passes that live device to `plan_llama_vram`
    #    - >1 discrete GPUs -> `-fa on -sm none -dev <live_primary>`
    #    - 0 discrete GPUs (iGPU-only) -> raises FatalCudaError
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    srv_exe = rt_dir / server_name
    srv_exe.write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "llama.dll"):
        (rt_dir / dll).write_bytes(b"vk")
    (rt_dir / "install-meta.json").write_text(
        json.dumps(
            {
                "version": rt_mod.PINNED_LLAMACPP_VERSION,
                "tag": rt_mod.PINNED_LLAMACPP_ABI_TAG,
                "backend": "vulkan",
                "devices": [
                    "Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 14500 MiB free)",
                ],
            }
        ),
        encoding="utf-8",
    )
    fake_gguf = ws.models_dir / "fake-hymt3.gguf"
    fake_gguf.write_bytes(b"GGUF")

    # Keep GPU probe empty during server launch to prove VRAM planning consumes the live selected ggml device.
    monkeypatch.setattr(vram_mod, "probe_gpus", lambda _s=None: [])
    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_dir)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf])

    captured_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 42424

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(cmd: list[str], **_kw: Any) -> _FakeProc:
        captured_cmds.append(list(cmd))
        return _FakeProc()

    class _FakeHttpClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get(self, _url: str) -> Any:
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(ls_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeHttpClient)
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)

    single_dgpu = [
        {
            "name": "Vulkan1",
            "description": "AMD Radeon RX 7800 XT",
            "type": 1,
            "backend": "vulkan",
            "total_mb": 16368,
            "free_mb": 14500,
        }
    ]
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: (single_dgpu, "Vulkan1"))

    mgr = ls_mod.LlamaServerManager(ws, GpuCoordinator())
    server_status_logs: list[str] = []
    try:
        ep = mgr.ensure_running(snap, on_status=server_status_logs.append)
        assert ep.plan.parallel == 8
        assert captured_cmds
        cmd_single = captured_cmds[-1]
        assert "-fa" in cmd_single and cmd_single[cmd_single.index("-fa") + 1] == "on"
        assert "-sm" in cmd_single and cmd_single[cmd_single.index("-sm") + 1] == "none"
        assert "-dev" in cmd_single and cmd_single[cmd_single.index("-dev") + 1] == "Vulkan1"
        assert "正在加载本地翻译模型，请稍候..." in server_status_logs
        assert any(line.startswith("本地翻译服务已就绪") for line in server_status_logs)
    finally:
        mgr.shutdown()

    multi_dgpu = [
        {"name": "Vulkan2", "description": "AMD Radeon RX 7900 XTX", "type": 1, "total_mb": 24560, "free_mb": 22000},
        {"name": "Vulkan1", "description": "AMD Radeon RX 6600", "type": 1, "total_mb": 8176, "free_mb": 7200},
    ]
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: (multi_dgpu, "Vulkan2"))
    try:
        mgr.ensure_running(snap)
        cmd_multi = captured_cmds[-1]
        assert "-fa" in cmd_multi and cmd_multi[cmd_multi.index("-fa") + 1] == "on"
        assert "-sm" in cmd_multi and cmd_multi[cmd_multi.index("-sm") + 1] == "none"
        assert "-dev" in cmd_multi and cmd_multi[cmd_multi.index("-dev") + 1] == "Vulkan2"
    finally:
        mgr.shutdown()

    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: ([], ""))
    with pytest.raises(FatalCudaError, match="独立显卡"):
        mgr.ensure_running(snap)

    # Missing ggml shared libraries in a Vulkan runtime must fail loudly as LLAMACPP_MISSING (not GPU hardware fault).
    (rt_dir / "ggml.dll").unlink()
    try:
        with pytest.raises(AppError, match="共享库") as exc_missing_lib:
            mgr.ensure_running(snap)
        assert exc_missing_lib.value.code == "LLAMACPP_MISSING"
        assert not isinstance(exc_missing_lib.value, FatalCudaError)
    finally:
        (rt_dir / "ggml.dll").write_bytes(b"vk")

    # P2-05: Windows DLL-missing / arch-mismatch exit codes (0xC0000135 / 0xC000007B) classify as LLAMACPP_MISSING,
    # never isolating a healthy GPU.
    monkeypatch.setattr(ls_mod, "probe_ggml_discrete_gpus", lambda *_a, **_kw: (single_dgpu, "Vulkan1"))
    for bad_dll_rc in (-1073741515, -1073741701):  # 0xC0000135, 0xC000007B
        class _DeadDllProc(_FakeProc):
            def poll(self, _rc: int = bad_dll_rc) -> int | None:
                return _rc

        monkeypatch.setattr(ls_mod.subprocess, "Popen", lambda _cmd, _cls=_DeadDllProc, **_kw: _cls())
        with pytest.raises(AppError, match="DLL") as exc_dll:
            mgr.ensure_running(snap)
        assert exc_dll.value.code == "LLAMACPP_MISSING"
        assert not isinstance(exc_dll.value, FatalCudaError)
    monkeypatch.setattr(ls_mod.subprocess, "Popen", _fake_popen)

    # 3. CLI `doctor` (text + --json) surfaces AMD Vulkan backend and runtime cleanly.
    import app.diagnostics as diag_mod

    monkeypatch.setattr(diag_mod, "find_media_tool", lambda name, _p=None: Path(f"C:/bin/{name}.exe"))
    monkeypatch.setattr(rt_mod, "probe_gpus", lambda _s=None: [amd_8g])
    rc_json = run_cli(["doctor", "--json"], paths=ws)
    assert rc_json == 0
    doc_json = json.loads(capsys.readouterr().out)
    assert doc_json["ok"] is True
    assert doc_json["cuda"]["backend"] == "vulkan"
    assert doc_json["cuda"]["devices"][0]["vendor"] == "amd"

    rc_txt = run_cli(["doctor"], paths=ws)
    assert rc_txt == 0
    doc_txt = capsys.readouterr().out
    assert "AMD GPU (Vulkan)" in doc_txt
    assert "Vulkan 推理运行库" in doc_txt


def test_nas_safe_non_dot_temp_files_hidden_attr_clear_and_reexport_strip_punctuation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ctypes
    import os

    from core import paths as paths_mod
    from pipeline import publisher as pub_mod

    ws = WorkspacePaths(tmp_path / "nas_strip_ws")
    ws.ensure_runtime_dirs()

    # 1. Verify neither `write_bytes_atomic` nor `write_srt_with_policy` creates dot-prefixed temp files
    #    (which Linux/Samba NAS shares mark as Hidden and preserve across renames).
    seen_tmp_names: list[str] = []
    orig_replace = pub_mod.replace_atomically
    orig_paths_replace = paths_mod.replace_atomically

    def _track_replace(src: Path, dst: Path) -> None:
        seen_tmp_names.append(src.name)
        orig_replace(src, dst)

    def _track_paths_replace(src: Path, dst: Path) -> None:
        seen_tmp_names.append(src.name)
        orig_paths_replace(src, dst)

    monkeypatch.setattr(pub_mod, "replace_atomically", _track_replace)
    monkeypatch.setattr(paths_mod, "replace_atomically", _track_paths_replace)

    out_srt = tmp_path / "sample-nas.srt"
    if os.name == "nt":
        # Simulate an existing Hidden `.srt` left over from an older NAS export.
        out_srt.write_text("old", encoding="utf-8")
        ctypes.windll.kernel32.SetFileAttributesW(str(out_srt), 0x2)
        assert (int(ctypes.windll.kernel32.GetFileAttributesW(str(out_srt))) & 0x2) != 0

    pub_mod.write_srt_with_policy(b"1\n00:00:00,500 --> 00:00:02,000\nhello\n", out_srt)
    assert seen_tmp_names and all(not name.startswith(".") for name in seen_tmp_names)
    if os.name == "nt":
        attrs = int(ctypes.windll.kernel32.GetFileAttributesW(str(out_srt)))
        assert attrs != 0xFFFFFFFF and (attrs & 0x2) == 0

    # 2. Publishing with strip_punctuation=False preserves raw archive, and reexport_from_generation
    #    respects strip_punctuation=True dynamically without re-running ASR/translation.
    video = tmp_path / "sample-punct.mp4"
    video.write_bytes(b"v")
    pub = pub_mod.publish_job_outputs(
        ws,
        job_id="punct-job",
        run_id="r1",
        video_path=video,
        target_srt_path=tmp_path / "sample-punct.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "本当に？"}],
        translations=["——真的吗？！---"],
        run_log_path=None,
        strip_punctuation=False,
    )
    assert "---" in pub.exported_srt_path.read_text(encoding="utf-8")
    reexp_path, cnt = pub_mod.reexport_from_generation(
        pub.generation_dir,
        mode="zh",
        target_srt_path=tmp_path / "sample-punct-clean.srt",
        strip_punctuation=True,
    )
    assert cnt == 1
    clean_txt = reexp_path.read_text(encoding="utf-8")
    assert "真的吗" in clean_txt and "---" not in clean_txt and "？" not in clean_txt and "！" not in clean_txt


def test_multilingual_source_lang_prompt_audio_cache_and_formatting(tmp_path: Path) -> None:
    from asr.cache import compute_asr_signature
    from asr.moss_spec import DEFAULT_MOSS_PROMPT, build_moss_prompt
    from core.media import AudioStreamInfo, select_preferred_audio_stream
    from llm.cache import build_film_cache_key
    from llm.prompt import build_system_prompt, resolve_glossary_entries
    from subtitles.ja_style import format_ja_cue

    ws = WorkspacePaths(tmp_path / "multilang_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    snap_default = settings.current()
    snap_en = snap_default.with_overrides(ASR_SOURCE_LANG="en")
    snap_auto = snap_default.with_overrides(ASR_SOURCE_LANG="auto")

    # 1. Default (`ASR_SOURCE_LANG=""`) stays byte-for-byte identical to existing Japanese prompts and caches.
    assert build_moss_prompt() == DEFAULT_MOSS_PROMPT
    assert build_moss_prompt(source_lang="auto") == DEFAULT_MOSS_PROMPT
    en_prompt = build_moss_prompt(source_lang="en")
    assert "英语" in en_prompt and "保留原语言转写" in en_prompt
    assert build_moss_prompt(prompt_override="Custom prompt", source_lang="en") == "Custom prompt"

    sig_default = compute_asr_signature(snap_default, model_sha256="aa", mmproj_sha256="bb")
    sig_en = compute_asr_signature(snap_en, model_sha256="aa", mmproj_sha256="bb")
    sig_auto = compute_asr_signature(snap_auto, model_sha256="aa", mmproj_sha256="bb")
    assert sig_default != sig_en and sig_default != sig_auto

    # 2. Multi-track audio selection respects `preferred_lang`.
    streams = (
        AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", title="Japanese", is_default=False),
        AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", title="English", is_default=True),
        AudioStreamInfo(stream_index=3, audio_ordinal=2, language="rus", title="Russian", is_default=False),
    )
    assert select_preferred_audio_stream(streams, preferred_lang="").audio_ordinal == 0  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="en").audio_ordinal == 1  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="Russian").audio_ordinal == 2  # type: ignore[union-attr]
    assert select_preferred_audio_stream(streams, preferred_lang="auto").audio_ordinal == 1  # type: ignore[union-attr]

    # 3. Translation prompt & cache key adapt cleanly for non-Japanese sources without invalidating Japanese defaults.
    sys_ja = build_system_prompt(target_lang="简体中文", glossary="", term_male="肉棒", term_female="小穴")
    sys_en = build_system_prompt(
        target_lang="简体中文",
        glossary="Alice-爱丽丝",
        term_male="肉棒",
        term_female="小穴",
        source_lang="en",
    )
    assert "专业日语字幕译者" in sys_ja and "肉棒" in sys_ja
    assert "专业en字幕译者" in sys_en and "专业日语字幕译者" not in sys_en
    assert "肉棒" not in sys_en and "Alice -> 爱丽丝" in sys_en
    assert resolve_glossary_entries("", target_lang="简体中文", term_male="肉棒", source_lang="en") == []

    cues = [{"text": "Are you ready?", "continues_from_previous": False, "continues_into_next": False}]
    key_ja = build_film_cache_key(cues, backend="openai", model_id="m1", target_lang="简体中文", glossary="")
    key_en = build_film_cache_key(
        cues, backend="openai", model_id="m1", target_lang="简体中文", glossary="", source_lang="en"
    )
    assert key_ja != key_en

    # 4. Non-Japanese source subtitle formatting preserves ASCII punctuation instead of converting to fullwidth.
    assert format_ja_cue("Are you ready?", source_lang="en") == "Are you ready?"
    assert format_ja_cue("本当に?", source_lang="") == "本当に？"


def test_runner_sequential_audio_progress_and_unexpected_traceback_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.runner as runner_mod
    from core.events import EventBus, StageId
    from core.media import AudioStreamInfo, MediaProbeInfo

    ws = WorkspacePaths(tmp_path / "runner_diag_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    bus = EventBus()
    events: list[Any] = []
    bus.subscribe_sync(events.append)
    runner = PipelineRunner(ws, settings, store, event_bus=bus)

    # 1. MP4 with real video enables sequential_video_read and formats extracting progress as `提取音频 45%`.
    vid_mp4 = tmp_path / "sample-seq.mp4"
    vid_mp4.write_bytes(b"fake-mp4")
    seen_extract_kw: dict[str, Any] = {}

    aud0 = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=98.5)
    monkeypatch.setattr(
        runner_mod,
        "probe_media_info",
        lambda *_a, **_kw: MediaProbeInfo(
            duration_s=100.0,
            audio_streams=(aud0,),
            selected_audio=aud0,
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            has_video_stream=True,
        ),
    )

    def _fake_extract_prog(_v: Path, out_wav: Path, **kw: Any) -> Path:
        seen_extract_kw.update(kw)
        on_prog = kw.get("on_progress")
        if on_prog is not None:
            on_prog(0.45)
            on_prog(1.0)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_prog)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.0, "speaker": "S01", "text": "テスト"}],
    )

    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_mp4, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_ok = runner.execute_job(ids[0])
    assert res_ok is not None and res_ok.status == "done"
    assert seen_extract_kw.get("sequential_video_read") is True
    assert seen_extract_kw.get("duration_s") == pytest.approx(100.0)
    assert seen_extract_kw.get("audio_duration_s") == pytest.approx(98.5)
    extract_labels = [ev.label for ev in events if ev.kind == "job" and ev.stage == StageId.EXTRACTING_AUDIO.value]
    assert "提取音频" in extract_labels
    assert "提取音频 45%" in extract_labels
    assert "提取音频 100%" in extract_labels

    # 2. Unexpected non-AppError exception writes full traceback to per-job `.run.log`.
    vid_err = tmp_path / "sample-tb.mp4"
    vid_err.write_bytes(b"fake-err-mp4")
    monkeypatch.setattr(
        runner_mod,
        "extract_audio_16k_wav",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("synthetic unexpected boom")),
    )
    ids2, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_err, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_err = runner.execute_job(ids2[0])
    assert res_err is not None and res_err.status == "failed" and res_err.error_code == "PIPELINE_ERROR"
    run_log = ws.job_logs_dir / ids2[0] / f"{vid_err.stem}.run.log"
    log_text = run_log.read_text(encoding="utf-8")
    assert "Traceback (most recent call last):" in log_text
    assert "ValueError: synthetic unexpected boom" in log_text

    # 3. Ultra-long media (>= 3.5 GiB theoretical PCM, e.g., 47.9h) automatically targets `.pcm` instead of `.wav`.
    vid_48h = tmp_path / "sample-48h.mp4"
    vid_48h.write_bytes(b"fake-48h-mp4")
    aud_48h = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=172502.64)
    seen_48h_paths: list[Path] = []
    monkeypatch.setattr(
        runner_mod,
        "probe_media_info",
        lambda *_a, **_kw: MediaProbeInfo(
            duration_s=172502.64,
            audio_streams=(aud_48h,),
            selected_audio=aud_48h,
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            has_video_stream=True,
        ),
    )

    def _fake_extract_pcm(_v: Path, out_audio: Path, **_kw: Any) -> Path:
        seen_48h_paths.append(out_audio)
        out_audio.parent.mkdir(parents=True, exist_ok=True)
        out_audio.write_bytes(np.zeros(16000 * 3, dtype="<i2").tobytes())
        return out_audio

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_pcm)
    ids3, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_48h, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_48h = runner.execute_job(ids3[0])
    assert res_48h is not None and res_48h.status == "done"
    assert len(seen_48h_paths) == 1 and seen_48h_paths[0].suffix == ".pcm"
    store.close()


def test_audit_p0_p1_cuda0_prompt_glossary_batch1_and_numbered_stem(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    from core import llama_runtime as rt_mod
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    import llm.local_server as ls_mod
    from llm.prompt import has_residual_kana
    from llm.translator import plan_translation_batches
    from pipeline import publisher as pub_mod

    # 1. `has_residual_kana` recognizes Japanese target aliases (`日语`, `日文`, `jp`).
    for ja_lang in ("日语", "日文", "日語", "jp", "ja", "Japanese"):
        assert has_residual_kana("ありがとう", target_lang=ja_lang) is False
    assert has_residual_kana("ありがとう", target_lang="简体中文") is True

    # 2. English subtitle lines with colons are not stripped by role-label cleanup.
    assert parse_local_single_reply("Warning: watch your step.") == "Warning: watch your step."
    assert parse_local_single_reply("Question: are you ready?") == "Question: are you ready?"
    assert parse_local_single_reply("S01: 好的") == "好的"

    # 3. `parse_glossary` prioritizes explicit operators (`=`, `->`) over `-` inside terms like `Wi-Fi`.
    assert [(e.source, e.target) for e in parse_glossary("Wi-Fi = 无线网\nX-Ray -> X光")] == [
        ("Wi-Fi", "无线网"),
        ("X-Ray", "X光"),
    ]

    # 4. Overlapping custom glossary entries mask longest match first in `check_cue_issues` (no false glossary fail).
    issues = check_cue_issues(
        "大山を見ている",
        "正在看大山峰",
        target_lang="简体中文",
        glossary_entries=parse_glossary("大山-大山峰\n山-小山"),
    )
    assert issues == []

    # 5. Single-cue mode (`max_items=1`) never packs continuation cues into multi-item batches.
    cues = [
        {"id": 0, "text": "A", "continues_into_next": True},
        {"id": 1, "text": "B", "continues_from_previous": True, "continues_into_next": True},
        {"id": 2, "text": "C", "continues_from_previous": True},
    ]
    assert plan_translation_batches(cues, [0, 1, 2], max_items=1, max_source_chars=200) == [[0], [1], [2]]

    # 6. `_split_numbered_stem` does not increment year suffixes like `movie.2025.srt`.
    assert pub_mod._split_numbered_stem(Path("movie.2025.srt")) == ("movie.2025", 0, ".srt")
    assert pub_mod._split_numbered_stem(Path("movie.01.srt")) == ("movie.01", 0, ".srt")
    assert pub_mod._split_numbered_stem(Path("movie.2.srt")) == ("movie", 2, ".srt")

    # 7. CUDA `LlamaServerManager` passes `-sm none -dev CUDA0` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` even for gpu_index=0.
    ws = WorkspacePaths(tmp_path / "cuda0_srv_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    rt_dir = ws.runtime_llama_dir
    rt_dir.mkdir(parents=True, exist_ok=True)
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (rt_dir / srv_name).write_bytes(b"srv")
    for dll in ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll", "cublas64_13.dll"):
        (rt_dir / dll).write_bytes(b"cuda")
    (rt_dir / "install-meta.json").write_text(
        json.dumps({"version": rt_mod.PINNED_LLAMACPP_VERSION, "tag": rt_mod.PINNED_LLAMACPP_ABI_TAG, "backend": "cuda"}),
        encoding="utf-8",
    )
    fake_gguf = ws.models_dir / "hymt3.gguf"
    fake_gguf.write_bytes(b"GGUF")

    monkeypatch.setattr(ls_mod, "ensure_llama_runtime", lambda *_a, **_kw: rt_dir)
    monkeypatch.setattr(ls_mod, "resolve_gguf_files", lambda *_a, **_kw: [fake_gguf])
    monkeypatch.setattr(
        ls_mod,
        "plan_llama_vram",
        lambda *_a, **_kw: ls_mod.LlamaVramPlan(
            ctx_per_slot=2048, parallel=4, total_ctx=8192, estimated_vram_mib=5600.0, gpu_index=0
        ),
    )
    monkeypatch.setattr(
        rt_mod,
        "probe_gpus",
        lambda _s=None: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7200, used_mb=988, compute_cap="8.9")],
    )

    seen_spawn: list[tuple[list[str], dict[str, str]]] = []

    class _FakeCudaProc:
        pid = 99991

        def poll(self) -> int | None:
            return None

    def _fake_popen(cmd: list[str], **kw: Any) -> _FakeCudaProc:
        seen_spawn.append((list(cmd), dict(kw.get("env") or {})))
        return _FakeCudaProc()

    class _FakeHealthClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeHealthClient:
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def get(self, _url: str) -> Any:
            return type("_Resp", (), {"status_code": 200})()

    monkeypatch.setattr(ls_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(ls_mod.httpx, "Client", _FakeHealthClient)
    monkeypatch.setattr(ls_mod, "terminate_process_tree", lambda *_a, **_kw: True)

    mgr = ls_mod.LlamaServerManager(ws, gpu=GpuCoordinator())
    try:
        mgr.ensure_running(snap)
        assert len(seen_spawn) == 1
        cmd, env = seen_spawn[0]
        assert "-sm" in cmd and cmd[cmd.index("-sm") + 1] == "none"
        assert "-dev" in cmd and cmd[cmd.index("-dev") + 1] == "CUDA0"
        assert env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    finally:
        mgr.shutdown()


def test_zero_dialogue_skips_empty_srt_and_guards_archive_reexport_mux_and_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fastapi.testclient import TestClient

    import cli as cli_mod
    from core.errors import AppError
    from core.events import EventBus
    from core.media import AudioStreamInfo, MediaProbeInfo
    from core.mux import prepare_mux_tracks_from_generation
    from core.store import JobStore, NewJobRequest
    from pipeline import publisher as pub_mod
    from pipeline import runner as runner_mod
    from web.app import create_app

    ws = WorkspacePaths(tmp_path / "zero_cue_ws")
    ws.ensure_runtime_dirs()

    # 1. Direct `publish_job_outputs` with 0 cues skips writing target `.srt` and preserves any existing file.
    vid_keep = tmp_path / "sample-existing.mp4"
    vid_keep.write_bytes(b"fake-mp4")
    existing_srt = tmp_path / "sample-existing.srt"
    existing_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n已有字幕\n", encoding="utf-8")

    pub_keep = pub_mod.publish_job_outputs(
        ws,
        job_id="job-keep",
        run_id="run-keep",
        video_path=vid_keep,
        target_srt_path=existing_srt,
        mode="zh",
        target_lang="简体中文",
        cues=[],
        translations=None,
        run_log_path=None,
    )
    assert pub_keep.skipped_empty_export is True
    assert pub_keep.cue_count == 0
    assert pub_keep.export_error == ""
    assert existing_srt.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:01,000\n已有字幕\n"
    assert pub_mod.verify_generation_dir(pub_keep.generation_dir) is not None

    # 2. Manual reexport / verified export / MKV mux all refuse 0-source archives with `EMPTY_ARCHIVE` across all modes.
    for mode_arg in ("ja_only", "zh", "bilingual"):
        with pytest.raises(AppError) as re_err:
            pub_mod.reexport_from_generation(
                pub_keep.generation_dir,
                mode=mode_arg,
                target_srt_path=tmp_path / f"re_{mode_arg}.srt",
            )
        assert re_err.value.code == "EMPTY_ARCHIVE"
        assert not (tmp_path / f"re_{mode_arg}.srt").exists()

    with pytest.raises(AppError) as ev_err:
        pub_mod.export_verified_generation(pub_keep.generation_dir, tmp_path / "re_verified.srt")
    assert ev_err.value.code == "EMPTY_ARCHIVE"
    assert not (tmp_path / "re_verified.srt").exists()

    with pytest.raises(AppError) as mux_err:
        prepare_mux_tracks_from_generation(ws, pub_keep.generation_dir, mode="ja_only")
    assert mux_err.value.code == "EMPTY_ARCHIVE"

    # 3. Full `PipelineRunner.execute_job` on a music-only video (0 ASR segments):
    #    completes as `done`, leaves no 0-byte `.srt`, logs clear notice in BOTH live & archived `.run.log`.
    vid_silent = tmp_path / "sample-silent.mp4"
    vid_silent.write_bytes(b"fake-silent-mp4")
    silent_srt = tmp_path / "sample-silent.srt"

    aud = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", duration_s=12.0)
    monkeypatch.setattr(
        runner_mod,
        "probe_media_info",
        lambda *_a, **_kw: MediaProbeInfo(
            duration_s=12.0,
            audio_streams=(aud,),
            selected_audio=aud,
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            has_video_stream=True,
        ),
    )

    def _fake_extract(_v: Path, out_wav: Path, **_kw: Any) -> Path:
        import wave

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    bus = EventBus()
    logs: list[str] = []
    bus.subscribe_sync(lambda ev: logs.append(ev.message) if ev.kind == "log" and ev.message else None)
    runner = runner_mod.PipelineRunner(ws, settings, store, event_bus=bus)
    monkeypatch.setattr(runner.asr_worker, "transcribe_chunks", lambda *_a, **_kw: [])

    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_silent, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    jid = ids[0]
    res = runner.execute_job(jid)
    assert res is not None
    assert res.status == "done"
    assert res.cue_count == 0
    assert res.srt_path == ""
    assert not silent_srt.exists()
    assert any("未检测到有效对白（共 0 条字幕），未生成字幕文件" in m for m in logs)
    job_rec, _, _, _ = store.get_job(jid)
    assert (
        job_rec is not None
        and job_rec["status"] == "done"
        and job_rec["subtitle_cue_count"] == 0
        and job_rec["archive_has_source"] is False
    )
    archived_log = Path(str(job_rec["generation_dir"])) / f"{vid_silent.stem}.run.log"
    assert archived_log.is_file()
    assert "未检测到有效对白（共 0 条字幕），将跳过生成外部字幕文件" in archived_log.read_text(encoding="utf-8")
    assert pub_mod.verify_generation_dir(Path(str(job_rec["generation_dir"]))) is not None

    # 3b. Source speech exists (`source_cue_count == 1`), but current mode yields 0 exported cues
    #     (e.g. punctuation-only translation with `strip_punctuation=True`):
    #     skips empty external SRT while marking `archive_has_source=True`, allowing ja_only reexport & retranslate.
    vid_stripped = tmp_path / "sample-stripped.mp4"
    vid_stripped.write_bytes(b"fake-stripped-mp4")
    stripped_ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_stripped, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    stripped_jid = stripped_ids[0]
    st_started = store.start_run(stripped_jid)
    assert st_started is not None
    pub_stripped = pub_mod.publish_job_outputs(
        ws,
        job_id=stripped_jid,
        run_id=str(st_started["run_id"]),
        video_path=vid_stripped,
        target_srt_path=tmp_path / "sample-stripped.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 1.5, "speaker": "S01", "text": "おはよう"}],
        translations=["……"],
        run_log_path=None,
        strip_punctuation=True,
    )
    assert pub_stripped.skipped_empty_export is True
    assert pub_stripped.cue_count == 0
    assert pub_stripped.source_cue_count == 1
    assert not (tmp_path / "sample-stripped.srt").exists()
    store.finish_run(
        stripped_jid,
        str(st_started["run_id"]),
        status="done",
        subtitle_cue_count=0,
        duration_s=1.0,
        generation_dir=str(pub_stripped.generation_dir),
    )
    stripped_rec, _, _, _ = store.get_job(stripped_jid)
    assert stripped_rec is not None and stripped_rec["archive_has_source"] is True
    re_ja_dest, re_ja_n = pub_mod.reexport_from_generation(
        pub_stripped.generation_dir,
        mode="ja_only",
        target_srt_path=tmp_path / "sample-stripped.ja.srt",
    )
    assert re_ja_n == 1 and re_ja_dest.is_file()
    store.close()

    # 4. CLI `jobs reexport`, `jobs mux`, and `jobs retranslate` (incl. `--dry-run`) reject 0-source jobs with code 2.
    assert cli_mod.run_cli(["jobs", "reexport", jid, "--mode", "ja_only", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "EMPTY_ARCHIVE"
    assert not (tmp_path / "sample-silent.ja.srt").exists()

    assert cli_mod.run_cli(["jobs", "mux", jid, "--mode", "ja_only", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "EMPTY_ARCHIVE"
    assert not (tmp_path / "sample-silent.sub.mkv").exists()

    assert cli_mod.run_cli(["jobs", "retranslate", jid, "--dry-run", "--json"], paths=ws) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "EMPTY_ARCHIVE"

    # 5. Web API rejects reexport/mux/retranslate on 0-source job (400 EMPTY_ARCHIVE),
    #    allows retranslate on has-source-0-exported job, AND ignores pre-existing sibling `.srt` on play/open-folder.
    from web import app as app_mod

    seen_play: list[tuple[Path, Path | None]] = []
    seen_reveal: list[Path] = []
    monkeypatch.setattr(app_mod, "open_video_with_subtitle", lambda vp, sp: seen_play.append((vp, sp)))
    monkeypatch.setattr(app_mod, "reveal_in_folder", lambda tp: seen_reveal.append(tp))
    # Place an unrelated pre-existing `.srt` at the planned output path after 0-cue completion.
    silent_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n旧字幕\n", encoding="utf-8")

    app = create_app(paths=ws, start_background_probes=False, start_worker=False)
    with TestClient(app, base_url="http://127.0.0.1:2233") as client:
        r_re = client.post(f"/api/jobs/{jid}/reexport", json={"mode": "ja_only", "output_dir": ""})
        assert r_re.status_code == 400 and r_re.json()["code"] == "EMPTY_ARCHIVE"
        r_mux = client.post(f"/api/jobs/{jid}/mux", json={"mode": "ja_only", "output_dir": ""})
        assert r_mux.status_code == 400 and r_mux.json()["code"] == "EMPTY_ARCHIVE"
        assert app.state.runtime.mux_status()["state"] == "idle"
        r_rt_empty = client.post(f"/api/jobs/{jid}/retranslate", json={"mode": "zh"})
        assert r_rt_empty.status_code == 400 and r_rt_empty.json()["code"] == "EMPTY_ARCHIVE"

        r_rt_src = client.post(f"/api/jobs/{stripped_jid}/retranslate", json={"mode": "zh"})
        assert r_rt_src.status_code == 200 and bool(r_rt_src.json().get("id"))

        assert client.post("/api/open-video", json={"job_id": jid}).status_code == 200
        assert seen_play == [(vid_silent.resolve(), None)]
        assert client.post("/api/open-folder", json={"job_id": jid}).status_code == 200
        assert seen_reveal == [vid_silent.resolve()]

    # 6. Corrupt `source_cue_count` in manifest.json (str / bool) never crashes `peek_generation_archive` or `list_jobs()`.
    for bad_val in ("corrupt", True, ["bad"]):
        bad_dir = tmp_path / f"bad_manifest_{type(bad_val).__name__}"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "x.bilingual.json").write_text("{}", encoding="utf-8")
        (bad_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": pub_mod.GENERATION_MANIFEST_SCHEMA,
                    "bilingual_filename": "x.bilingual.json",
                    "has_translation": False,
                    "source_cue_count": bad_val,
                }
            ),
            encoding="utf-8",
        )
        from core.archive import peek_generation_archive

        assert peek_generation_archive(str(bad_dir)) == (False, False, False, 0, 0)


def test_publish_archive_records_degraded_summary_and_peek_reads_it(tmp_path: Path) -> None:
    from core.archive import peek_generation_archive
    from pipeline.publisher import publish_job_outputs

    ws = WorkspacePaths(tmp_path / "deg_summary_ws")
    ws.ensure_runtime_dirs()
    video = tmp_path / "film.mp4"
    video.write_bytes(b"v")
    metadata = {
        "asr_degraded_ranges": [
            {"start": 10.0, "end": 40.0, "reason": "loop_detected", "empty": True},
            {"start": 60.0, "end": 70.0, "reason": "truncated_at_cap", "empty": False},
        ]
    }
    pub = publish_job_outputs(
        ws,
        job_id="job-deg",
        run_id="run-deg",
        video_path=video,
        target_srt_path=tmp_path / "film.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "ありがとう。"}],
        translations=["谢谢。"],
        run_log_path=None,
        metadata=metadata,
    )
    manifest_path = pub.generation_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["asr_degraded_count"] == 2
    assert manifest["asr_degraded_empty_count"] == 1
    assert peek_generation_archive(str(pub.generation_dir)) == (True, True, True, 2, 1)

    # Legacy manifest (written before this change) reads as zero counts.
    manifest.pop("asr_degraded_count")
    manifest.pop("asr_degraded_empty_count")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert peek_generation_archive(str(pub.generation_dir)) == (True, True, True, 0, 0)

    # Malformed counter values are tolerated as zero.
    manifest["asr_degraded_count"] = "3"
    manifest["asr_degraded_empty_count"] = True
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert peek_generation_archive(str(pub.generation_dir)) == (True, True, True, 0, 0)
