"""Structured subtitle export/formatting options shared across formatting, archive, and export pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SubtitleOptions:
    """Formatting preferences applied only at SRT export / MKV mux render time (never mutates archive source)."""

    strip_punctuation: bool = False
    wrap_lines: bool = True

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Any,
        *,
        strip_punctuation: bool | None = None,
        wrap_lines: bool | None = None,
    ) -> SubtitleOptions:
        return cls(
            strip_punctuation=(
                bool(strip_punctuation)
                if strip_punctuation is not None
                else bool(getattr(snapshot, "strip_punctuation", False))
            ),
            wrap_lines=(
                bool(wrap_lines)
                if wrap_lines is not None
                else bool(getattr(snapshot, "wrap_lines", True))
            ),
        )
