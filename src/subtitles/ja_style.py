"""Japanese subtitle text formatting per Netflix Japanese Timed Text Style Guide."""

from __future__ import annotations

import re
import unicodedata

from core.settings import is_default_japanese_source

_FULLWIDTH_EAW = frozenset({"W", "F", "A"})
HALFWIDTH_SPACE = " "
FULLWIDTH_SPACE = "　"

_MARKUP_TAG_RE = re.compile(r"</?\s*(?:i|b|u|em|strong|font)(?:\s[^>]*)?>|\{\\[^}]*\}", re.IGNORECASE)
_ELLIPSIS_SOURCE_RE = re.compile(r"(?:[…⋯‥]|\.{2,}|・{3,}|·{3,})+")
_TERMINAL_COMBO_RE = re.compile(r"[？！]{2,}")
_SPACE_RUN_RE = re.compile(r"[ \t　]+")
_CLOSING_BRACKETS = "」』）】》〉〕］｝”’)"
_PUNCT_BEFORE_CLOSER_RE = re.compile(rf"[。、]+(?=[{re.escape(_CLOSING_BRACKETS)}])")
_TERMINAL_MARK_RE = re.compile(rf"([？！])(?=[^\s\n{re.escape(_CLOSING_BRACKETS)}])")

_BREAK_AFTER_FREE = frozenset("？！…」』）】》〉”’")
_BREAK_BEFORE_BAD = frozenset("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮー〜～？！…、。」』）】》〉”’々ゝゞ")
_BREAK_AFTER_BAD = frozenset("「『（【《〈“‘(")
_LINE_OVERFLOW_WEIGHT = 100.0
_STRIP_EXTRA_SYMBOLS = frozenset("~～〜♪♫♬♩★☆♥♡|｜─━═")


def _is_kana_letter(ch: str) -> bool:
    return ("\u3041" <= ch <= "\u3096") or ("\u30a1" <= ch <= "\u30fa")


def strip_subtitle_punctuation(text: str) -> str:
    """Replace punctuation and decorative dashes/symbols with spaces while preserving numbers, contractions, and kana `ー`."""
    raw = str(text or "").replace("\\n", "\n")
    out_lines: list[str] = []
    for line in raw.split("\n"):
        chars: list[str] = []
        n = len(line)
        for i, ch in enumerate(line):
            prev_ch = line[i - 1] if i > 0 else ""
            next_ch = line[i + 1] if i + 1 < n else ""
            if ch == "ー":
                # Keep single Japanese prolonged sound mark after kana (e.g. ラーメン), strip standalone/repeated dashes.
                if _is_kana_letter(prev_ch) and next_ch != "ー":
                    chars.append(ch)
                else:
                    chars.append(" ")
                continue
            if ch in (".", ",", ":") and prev_ch.isascii() and prev_ch.isdigit() and next_ch.isascii() and next_ch.isdigit():
                chars.append(ch)
                continue
            if ch == "%" and prev_ch.isascii() and prev_ch.isdigit():
                chars.append(ch)
                continue
            if ch in ("'", "’") and prev_ch.isascii() and prev_ch.isalpha() and next_ch.isascii() and next_ch.isalpha():
                chars.append(ch)
                continue
            if ch in _STRIP_EXTRA_SYMBOLS or unicodedata.category(ch).startswith("P"):
                chars.append(" ")
                continue
            chars.append(ch)
        cleaned = _SPACE_RUN_RE.sub(" ", "".join(chars)).strip()
        if cleaned:
            out_lines.append(cleaned)
    return "\n".join(out_lines)


def _collapse_spaces(line: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        return FULLWIDTH_SPACE if FULLWIDTH_SPACE in match.group(0) else HALFWIDTH_SPACE

    return _SPACE_RUN_RE.sub(_replace, line)


def normalize_ja_subtitle_text(text: str) -> str:
    normalized = str(text or "")
    normalized = _MARKUP_TAG_RE.sub("", normalized)
    normalized = _ELLIPSIS_SOURCE_RE.sub("…", normalized)
    normalized = normalized.replace("?", "？").replace("!", "！")
    normalized = _TERMINAL_COMBO_RE.sub(lambda m: m.group(0)[0], normalized)
    normalized = _PUNCT_BEFORE_CLOSER_RE.sub("", normalized)
    normalized = normalized.replace("、", HALFWIDTH_SPACE)
    normalized = normalized.replace("。", FULLWIDTH_SPACE)
    normalized = _TERMINAL_MARK_RE.sub(r"\1" + FULLWIDTH_SPACE, normalized)
    lines = [_collapse_spaces(line).strip() for line in normalized.replace("\\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def _is_katakana(char: str) -> bool:
    return "ァ" <= char <= "ヶ"


def _ja_break_cost(text: str, position: int) -> float:
    prev_ch = text[position - 1]
    next_ch = text[position]
    if next_ch in _BREAK_BEFORE_BAD or prev_ch in _BREAK_AFTER_BAD:
        return 4.0
    if prev_ch.isascii() and prev_ch.isalnum() and next_ch.isascii() and next_ch.isalnum():
        return 6.0
    if _is_katakana(prev_ch) and _is_katakana(next_ch):
        return 6.0
    if prev_ch.isspace() or prev_ch in _BREAK_AFTER_FREE:
        return 0.0
    if "ぁ" <= prev_ch <= "ゟ" and "一" <= next_ch <= "鿿":
        return 0.5
    return 3.0


def wrap_ja_subtitle_text(text: str, *, line_max_units: float = 13.0) -> str:
    flat = _collapse_spaces(str(text or "").replace("\\n", "\n").replace("\n", HALFWIDTH_SPACE)).strip()
    if not flat or line_max_units <= 0:
        return flat

    eaw = unicodedata.east_asian_width
    widths = [1.0 if eaw(ch) in _FULLWIDTH_EAW else 0.5 for ch in flat]
    total_units = sum(widths)
    if total_units <= line_max_units:
        return flat

    best_pos: int | None = None
    best_cost = float("inf")
    prefix_units = 0.0
    for pos in range(1, len(flat)):
        left_w = widths[pos - 1]
        prefix_units += left_w
        top_u = prefix_units - (left_w if flat[pos - 1].isspace() else 0.0)
        bot_u = (total_units - prefix_units) - (widths[pos] if flat[pos].isspace() else 0.0)
        cost = _ja_break_cost(flat, pos)
        if top_u > bot_u:
            cost += (top_u - bot_u) * 0.6
        else:
            cost += (bot_u - top_u) * 0.15
        if top_u <= 2.0 or bot_u <= 2.0:
            cost += 8.0
        cost += max(0.0, top_u - line_max_units) * _LINE_OVERFLOW_WEIGHT
        cost += max(0.0, bot_u - line_max_units) * _LINE_OVERFLOW_WEIGHT
        if cost < best_cost:
            best_cost = cost
            best_pos = pos

    if best_pos is None:
        return flat
    top = flat[:best_pos].strip()
    bottom = flat[best_pos:].strip()
    if not top or not bottom:
        return flat
    return f"{top}\n{bottom}"


def _normalize_generic_source_text(text: str) -> str:
    normalized = _MARKUP_TAG_RE.sub("", str(text or ""))
    lines = [_SPACE_RUN_RE.sub(" ", line).strip() for line in normalized.replace("\\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def format_ja_cue(
    text: str,
    *,
    line_max_units: float = 13.0,
    strip_punctuation: bool = False,
    source_lang: str = "",
    wrap_lines: bool = True,
) -> str:
    ja_source = is_default_japanese_source(source_lang)
    norm_fn = normalize_ja_subtitle_text if ja_source else _normalize_generic_source_text
    eff_max_units = line_max_units if ja_source else max(line_max_units, 21.0)
    # Preserve explicit multi-speaker dialogue lines (starting with `—` or `-`) intact.
    raw_lines = [ln.strip() for ln in str(text or "").replace("\\n", "\n").split("\n") if ln.strip()]
    if len(raw_lines) == 2 and all(ln.startswith(("—", "―", "-")) for ln in raw_lines):
        if strip_punctuation:
            stripped = [strip_subtitle_punctuation(norm_fn(ln)) for ln in raw_lines]
            return "\n".join(ln for ln in stripped if ln)
        return "\n".join(norm_fn(ln) for ln in raw_lines)
    normalized = norm_fn(text)
    if strip_punctuation:
        normalized = strip_subtitle_punctuation(normalized)
    return wrap_ja_subtitle_text(normalized, line_max_units=(eff_max_units if wrap_lines else 0.0))
