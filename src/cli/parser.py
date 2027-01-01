"""CLI argument parser and one-shot configuration override builders."""

from __future__ import annotations

import argparse
from pathlib import Path

from cli.output import CliUsageError, JsonFriendlyArgumentParser
from core.mux import VALID_MUX_MODES
from core.paths import WorkspacePaths
from core.settings import (
    SPEC_BY_KEY,
    VALID_SUBTITLE_MODES,
    VALID_TRANSLATION_BACKENDS,
    ConfigSnapshot,
)


def resolve_local_file_hint(raw_value: str, ws: WorkspacePaths) -> Path | None:
    cleaned = str(raw_value or "").strip()
    if not cleaned:
        return None
    direct = Path(cleaned).expanduser()
    if direct.is_file():
        return direct.resolve()
    if not direct.is_absolute():
        rel = (ws.root / direct).resolve()
        if rel.is_file():
            return rel
    return None


def parse_set_pairs(pairs: list[str]) -> dict[str, str]:
    updates: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise CliUsageError("INVALID_ARGS", f"无效的 KEY=VALUE 参数：{pair}")
        k, v = pair.split("=", 1)
        key = k.strip()
        spec = SPEC_BY_KEY.get(key)
        if spec is None:
            raise CliUsageError("UNKNOWN_SETTING", f"未知配置项：{key!r}")
        val = v.strip()
        if spec.kind == "choice" and spec.choices:
            raw_val = val
            if all(c == c.lower() for c in spec.choices):
                val = val.lower()
            if val not in spec.choices:
                raise CliUsageError(
                    "INVALID_ARGS",
                    f"无效的 {key} {raw_val!r}，允许取值：{', '.join(spec.choices)}",
                )
        updates[key] = val
    return updates


def resolve_max_workers(args: argparse.Namespace, eff_snap: ConfigSnapshot) -> int:
    raw = int(getattr(args, "max_workers", 0) or 0)
    if raw == 0:
        return int(eff_snap.get("TRANSLATION_MAX_WORKERS", 4))
    if raw < 1 or raw > 64:
        raise CliUsageError("INVALID_ARGS", f"无效的 --max-workers {raw}，允许范围：1 到 64。")
    return raw


def build_snapshot_overrides(
    args: argparse.Namespace,
    ws: WorkspacePaths,
    *,
    effective_backend: str,
) -> dict[str, str]:
    overrides: dict[str, str] = {}
    raw_sets = getattr(args, "set_pairs", None) or []
    if raw_sets:
        overrides.update(parse_set_pairs(raw_sets))

    source_lang = str(getattr(args, "source_lang", "") or "").strip()
    if source_lang:
        overrides["ASR_SOURCE_LANG"] = source_lang

    asr_repo = str(getattr(args, "asr_repo", "") or "").strip()
    if asr_repo:
        overrides["ASR_MODEL_REPO"] = asr_repo

    asr_model = str(getattr(args, "asr_model", "") or "").strip()
    if asr_model:
        local = resolve_local_file_hint(asr_model, ws)
        if local is not None:
            overrides["ASR_GGUF_PATH"] = str(local)
        else:
            overrides["ASR_MODEL_FILE"] = asr_model
            overrides["ASR_GGUF_PATH"] = ""

    asr_mmproj = str(getattr(args, "asr_mmproj", "") or "").strip()
    if asr_mmproj:
        local = resolve_local_file_hint(asr_mmproj, ws)
        if local is not None:
            overrides["ASR_MMPROJ_PATH"] = str(local)
        else:
            overrides["ASR_MMPROJ_FILE"] = asr_mmproj
            overrides["ASR_MMPROJ_PATH"] = ""

    asr_prompt = str(getattr(args, "asr_prompt", "") or "").strip()
    if asr_prompt:
        overrides["ASR_PROMPT"] = asr_prompt

    hotwords = str(getattr(args, "hotwords", "") or "").strip()
    if hotwords:
        overrides["ASR_HOTWORDS"] = hotwords

    model = str(getattr(args, "model", "") or "").strip()
    if model:
        if effective_backend == "openai":
            overrides["LLM_MODEL_NAME"] = model
        else:
            local = resolve_local_file_hint(model, ws)
            if local is not None:
                overrides["LOCAL_TRANSLATION_GGUF_PATH"] = str(local)
            else:
                overrides["LOCAL_TRANSLATION_MODEL_FILE"] = model
                overrides["LOCAL_TRANSLATION_GGUF_PATH"] = ""

    style = getattr(args, "style", None)
    if style is not None:
        overrides["TRANSLATION_STYLE"] = str(style).strip()

    glossary_parts: list[str] = []
    glossary_file = str(getattr(args, "glossary_file", "") or "").strip()
    if glossary_file:
        gpath = Path(glossary_file).expanduser().resolve()
        if not gpath.is_file():
            raise CliUsageError("GLOSSARY_NOT_FOUND", f"找不到词汇表文件：{gpath}")
        try:
            glossary_parts.append(gpath.read_text(encoding="utf-8-sig").strip())
        except (OSError, UnicodeError) as exc:
            raise CliUsageError(
                "GLOSSARY_READ_ERROR",
                f"无法读取词汇表文件 {gpath}（请确认为 UTF-8 编码）：{exc}",
            ) from exc
    glossary_inline = getattr(args, "glossary", None)
    if glossary_inline is not None:
        glossary_parts.append(str(glossary_inline).strip())
    if glossary_parts:
        overrides["TRANSLATION_CUSTOM_GLOSSARY"] = "\n".join(p for p in glossary_parts if p)

    filter_voc = getattr(args, "filter_vocalisations", None)
    if filter_voc is not None:
        overrides["SUBTITLE_FILTER_VOCALISATIONS"] = "1" if filter_voc else "0"

    strip_punct = getattr(args, "strip_punctuation", None)
    if strip_punct is not None:
        overrides["SUBTITLE_STRIP_PUNCTUATION"] = "1" if strip_punct else "0"

    wrap_lines = getattr(args, "wrap_lines", None)
    if wrap_lines is not None:
        overrides["SUBTITLE_WRAP_LINES"] = "1" if wrap_lines else "0"

    return overrides


def resolve_effective_backend_and_overrides(
    args: argparse.Namespace,
    ws: WorkspacePaths,
    snap: ConfigSnapshot,
) -> tuple[str, dict[str, str], ConfigSnapshot]:
    raw_sets = parse_set_pairs(getattr(args, "set_pairs", None) or [])
    backend = (
        str(getattr(args, "backend", "") or "").strip()
        or str(raw_sets.get("TRANSLATION_BACKEND", "") or "").strip()
        or snap.translation_backend
    )
    if backend not in VALID_TRANSLATION_BACKENDS:
        raise CliUsageError(
            "INVALID_ARGS",
            f"无效的翻译后端 {backend!r}，允许取值：{', '.join(VALID_TRANSLATION_BACKENDS)}",
        )
    overrides = build_snapshot_overrides(args, ws, effective_backend=backend)
    if str(getattr(args, "backend", "") or "").strip():
        overrides["TRANSLATION_BACKEND"] = backend
    eff_snap = snap.with_overrides(**{**overrides, "TRANSLATION_BACKEND": backend})
    return (backend, overrides, eff_snap)


def split_csv_arg(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in values or []:
        for part in str(raw or "").split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _add_common_override_args(parser: argparse.ArgumentParser, *, include_asr: bool) -> None:
    parser.add_argument("--backend", choices=VALID_TRANSLATION_BACKENDS, default="", help="覆盖翻译后端")
    parser.add_argument(
        "--source-lang",
        "--asr-lang",
        dest="source_lang",
        default="",
        help="覆盖源音视频语音语言（如 ja / en / ru / ko / auto，默认按日语优化）",
    )
    parser.add_argument("--target-lang", default="", help="覆盖目标语言")
    parser.add_argument("--max-workers", type=int, default=0, help="API 并发请求数")
    parser.add_argument("--model", default="", help="单次覆盖翻译模型名或本地 GGUF 路径（不改写 config.json）")
    parser.add_argument("--style", default=None, help="单次覆盖翻译风格指令")
    parser.add_argument("--glossary", default=None, help="单次覆盖自定义词汇表文本")
    parser.add_argument("--glossary-file", default="", help="从 UTF-8 文件读取本次任务的词汇表")
    parser.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    parser.add_argument(
        "--wrap-lines",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭长字幕自动拆行（默认开启）",
    )
    if include_asr:
        parser.add_argument("--asr-repo", default="", help="单次覆盖 ASR Hugging Face 模型仓库")
        parser.add_argument("--asr-model", default="", help="单次覆盖 ASR 主模型文件名或本地 GGUF 路径")
        parser.add_argument("--asr-mmproj", default="", help="单次覆盖 ASR 音频投影文件名或本地 GGUF 路径")
        parser.add_argument("--asr-prompt", default="", help="单次覆盖 ASR 提示词（优先级高于 --source-lang）")
        parser.add_argument("--hotwords", default="", help="单次覆盖 ASR 热词提示")
        parser.add_argument(
            "--filter-vocalisations",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="单次开启或关闭过滤纯喘息与语气词",
        )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖任意配置项（可重复使用，不改写 config.json）",
    )


def build_parser() -> JsonFriendlyArgumentParser:
    parser = JsonFriendlyArgumentParser(
        prog="jav-sub",
        description="jav-sub 字幕识别、翻译与自动化命令行",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="无头处理一个或多个视频/音频、目录或日文 SRT 并导出字幕")
    p_run.add_argument("videos", nargs="+", help="输入视频/音频文件、目录或日文 .srt 文件路径")
    p_run.add_argument("--recursive", "-r", action="store_true", help="输入为目录时递归扫描子目录中的视频与音频")
    p_run.add_argument("--mode", choices=VALID_SUBTITLE_MODES, default="zh", help="字幕输出模式")
    p_run.add_argument("--output", default="", help="单文件模式下的精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_run.add_argument("--output-dir", default="", help="输出目录（默认保存到源文件所在目录）")
    p_run.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default="overwrite",
        help="目标字幕已存在时的处理策略：overwrite（默认覆盖）/ skip（跳过）/ rename（另存新名）",
    )
    _add_common_override_args(p_run, include_asr=True)
    p_run.add_argument("--dry-run", action="store_true", help="仅预演输入展开、目标路径、冲突与生效参数，不执行推理")
    p_run.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件（--dry-run 输出单个 JSON）")

    # --- doctor ---
    p_doc = sub.add_parser("doctor", help="检查本机运行环境、GPU、FFmpeg 与模型就绪状态")
    p_doc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 诊断结果")

    # --- config ---
    p_cfg = sub.add_parser("config", help="查看、校验、修改、重置、测试代理或查询持久化配置 Schema")
    p_cfg.add_argument(
        "action",
        choices=("show", "validate", "set", "reset", "schema", "test-proxy"),
        nargs="?",
        default="show",
    )
    p_cfg.add_argument("pairs", nargs="*", help="KEY=VALUE（用于 set）或 KEY 列表（用于 reset）")
    p_cfg.add_argument("--protocol", default="", help="代理协议（仅 test-proxy，默认读取配置：http / https / socks5）")
    p_cfg.add_argument("--host", default="", help="代理主机地址（仅 test-proxy，默认读取配置）")
    p_cfg.add_argument("--port", default="", help="代理端口（仅 test-proxy，默认读取配置）")
    p_cfg.add_argument("--save", action="store_true", help="代理连通测试成功后写入 config/config.json（仅 test-proxy）")
    p_cfg.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    # --- jobs ---
    p_jobs = sub.add_parser("jobs", help="查询任务历史、读取结构化字幕、重导出、封装、重译、重试或删除")
    jobs_sub = p_jobs.add_subparsers(dest="jobs_action", required=True)

    p_jl = jobs_sub.add_parser("list", help="列出历史与当前队列任务")
    p_jl.add_argument("--status", action="append", default=[], help="按状态筛选（可逗号分隔，如 done,failed）")
    p_jl.add_argument("--limit", type=int, default=50, help="最多返回条数（默认 50，0 表示不限制）")
    p_jl.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_js = jobs_sub.add_parser("show", help="查看单个任务详情")
    p_js.add_argument("job_id", help="任务 ID")
    p_js.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jsub = jobs_sub.add_parser("subtitles", help="读取已完成任务经校验的结构化双语字幕（schema_version=1）")
    p_jsub.add_argument("job_id", help="任务 ID")
    p_jsub.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jrex = jobs_sub.add_parser("reexport", help="基于内部归档重新格式化并导出 SRT（无需 GPU）")
    p_jrex.add_argument("job_id", help="源任务 ID")
    p_jrex.add_argument("--mode", choices=VALID_SUBTITLE_MODES, default="", help="导出模式（默认沿用源任务模式）")
    p_jrex.add_argument("--output", default="", help="精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_jrex.add_argument("--output-dir", default="", help="输出目录（默认沿用源任务输出目录）")
    p_jrex.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default=None,
        help="目标已存在策略（未指定时：沿用原输出路径覆盖，新路径自动编号另存）",
    )
    p_jrex.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    p_jrex.add_argument(
        "--wrap-lines",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭长字幕自动拆行（默认开启）",
    )
    p_jrex.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jmux = jobs_sub.add_parser("mux", help="无损封装 MKV 软字幕（音视频零重编码，无需 GPU）")
    p_jmux.add_argument("job_id", help="源视频任务 ID")
    p_jmux.add_argument(
        "--mode",
        choices=VALID_MUX_MODES,
        default="",
        help="内嵌字幕轨模式：zh / bilingual / ja_only（原文） / dual（译文+原文双轨），默认沿用源任务模式",
    )
    p_jmux.add_argument("--output", default="", help="精确目标 .mkv 路径（不可与 --output-dir 同用，绝不覆盖源视频）")
    p_jmux.add_argument("--output-dir", default="", help="输出目录（默认保存到源视频所在目录）")
    p_jmux.add_argument(
        "--on-exists",
        choices=("rename", "overwrite", "skip"),
        default="rename",
        help="目标 .mkv 已存在时的策略（默认 rename 自动编号另存）",
    )
    p_jmux.add_argument(
        "--strip-punctuation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭去除字幕标点（空格替代）",
    )
    p_jmux.add_argument(
        "--wrap-lines",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="单次开启或关闭长字幕自动拆行（默认开启）",
    )
    p_jmux.add_argument("--dry-run", action="store_true", help="仅校验归档、源视频、空间与目标路径，不执行封装")
    p_jmux.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_jrt = jobs_sub.add_parser("retranslate", help="基于历史归档跳过识别，按当前或单次覆盖参数重新翻译")
    p_jrt.add_argument("job_id", help="源任务 ID")
    p_jrt.add_argument("--mode", choices=("zh", "bilingual"), default="", help="输出模式（zh 或 bilingual）")
    p_jrt.add_argument("--output", default="", help="精确目标 .srt 路径（不可与 --output-dir 同用）")
    p_jrt.add_argument("--output-dir", default="", help="输出目录（默认沿用源任务输出目录）")
    p_jrt.add_argument(
        "--on-exists",
        choices=("overwrite", "skip", "rename"),
        default=None,
        help="目标已存在策略（未指定时：沿用原输出路径覆盖，新路径自动编号另存）",
    )
    _add_common_override_args(p_jrt, include_asr=False)
    p_jrt.add_argument("--dry-run", action="store_true", help="仅预演重译目标路径与生效参数，不执行推理")
    p_jrt.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件")

    p_jretry = jobs_sub.add_parser("retry", help="重试失败、导出失败或已取消的任务（支持 --failed 按原顺序批量重试全部失败任务）")
    p_jretry.add_argument("job_id", nargs="?", default="", help="要重试的单个任务 ID（与 --failed 二选一）")
    p_jretry.add_argument("--failed", action="store_true", help="按原队列顺序批量重试全部失败与导出失败任务（与 job_id 二选一）")
    p_jretry.add_argument(
        "--mode",
        choices=VALID_SUBTITLE_MODES,
        default="",
        help="重试时切换字幕输出模式（zh / bilingual / ja_only，默认沿用原任务模式）",
    )
    _add_common_override_args(p_jretry, include_asr=True)
    p_jretry.add_argument("--dry-run", action="store_true", help="仅预演重试目标路径与生效参数，不执行任务")
    p_jretry.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件（--dry-run 输出单个 JSON）")

    p_jdel = jobs_sub.add_parser("delete", help="删除已结束任务记录（不删除已导出字幕或内部归档）")
    p_jdel.add_argument("job_id", nargs="?", default="", help="要删除的单个任务 ID（与 --finished 二选一）")
    p_jdel.add_argument("--finished", action="store_true", help="批量清除全部已结束任务记录")
    p_jdel.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    # --- models ---
    p_models = sub.add_parser("models", help="查看、预下载、检查/更新本地模型，或拉取远程 API 可用模型列表")
    models_sub = p_models.add_subparsers(dest="models_action", required=True)

    p_ms = models_sub.add_parser("status", help="查看 GPU 运行库、ASR 与本地翻译模型就绪状态")
    p_ms.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mp = models_sub.add_parser("prepare", help="显式预下载并校验运行库与模型权重")
    p_mp.add_argument("--backend", choices=VALID_TRANSLATION_BACKENDS, default="", help="目标翻译后端（默认读取配置）")
    p_mp.add_argument("--ja-only", action="store_true", help="仅准备运行库与语音识别模型，不下载本地翻译模型")
    p_mp.add_argument(
        "--runtime-only",
        action="store_true",
        help="仅准备并自检本地推理运行库（不下载或加载语音识别与翻译模型）",
    )
    p_mp.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖模型仓库/文件名等配置项（可重复使用，不改写 config.json）",
    )
    p_mp.add_argument("--json", action="store_true", dest="json_output", help="输出 JSONL 进度与汇总")

    p_mapi = models_sub.add_parser("list-api", help="拉取当前配置的 OpenAI 兼容 API 端点可用模型列表")
    p_mapi.add_argument("--base-url", default="", help="单次覆盖 OpenAI 兼容 API Base URL")
    p_mapi.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖 API / 代理相关配置项（可重复使用，不改写 config.json）",
    )
    p_mapi.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mc = models_sub.add_parser("check", help="检查 HuggingFace 最新默认语音识别模型权重与本地差异")
    p_mc.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖镜像/代理配置项（可重复使用，不改写 config.json）",
    )
    p_mc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_mu = models_sub.add_parser("update", help="下载、校验并切换默认语音识别模型至最新版本（或内置推荐版）")
    p_mu.add_argument("--bundled", action="store_true", help="切换到当前程序内置推荐版本，不联网查询 HF 最新提交")
    p_mu.add_argument(
        "--set",
        action="append",
        default=[],
        dest="set_pairs",
        metavar="KEY=VALUE",
        help="单次覆盖镜像/代理配置项（可重复使用，不改写 config.json）",
    )
    p_mu.add_argument("--dry-run", action="store_true", help="仅检查更新状态与预计下载大小，不执行下载")
    p_mu.add_argument("--json", action="store_true", dest="json_output", help="输出 JSONL 进度与汇总（--dry-run 输出单个 JSON）")

    # --- storage ---
    p_storage = sub.add_parser("storage", help="扫描工作区存储占用或按白名单安全清理")
    storage_sub = p_storage.add_subparsers(dest="storage_action", required=True)

    p_ss = storage_sub.add_parser("summary", help="扫描各分类与旧版模型可释放空间")
    p_ss.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    p_sc = storage_sub.add_parser("clean", help="按白名单安全清理指定分类或旧版模型（需 --yes）")
    p_sc.add_argument("--categories", action="append", default=[], help="待清理分类 ID（逗号分隔或重复传入）")
    p_sc.add_argument("--recommended", action="store_true", help="选中全部推荐安全清理分类")
    p_sc.add_argument("--model-items", action="append", default=[], help="待清理旧版模型条目 ID（逗号分隔或重复传入）")
    p_sc.add_argument("--yes", action="store_true", help="确认执行不可逆清理（必传）")
    p_sc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    return parser
