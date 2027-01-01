"""CLI structured JSON/NDJSON/stderr output helpers and argument error types."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from core.settings import SPEC_BY_KEY, mask_secret

_STREAMING_FIRST_TOKENS = frozenset({"run"})


class CliUsageError(Exception):
    """Structured CLI argument / validation error mapped to exit code 2."""

    def __init__(self, code: str, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code


class JsonFriendlyArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises `CliUsageError` instead of exiting directly on parse failure."""

    def error(self, message: str) -> Any:  # type: ignore[override]
        raise CliUsageError("INVALID_ARGS", message, exit_code=2)


def argv_wants_json(argv: list[str]) -> bool:
    return "--json" in argv


def argv_uses_stream(argv: list[str]) -> bool:
    if "--dry-run" in argv:
        return False
    positionals = [tok for tok in argv if not tok.startswith("-")]
    if not positionals:
        return False
    if positionals[0] in _STREAMING_FIRST_TOKENS:
        return True
    if len(positionals) >= 2 and positionals[0] == "jobs" and positionals[1] in ("retranslate", "retry"):
        return True
    if len(positionals) >= 2 and positionals[0] == "models" and positionals[1] in ("prepare", "update"):
        return True
    return False


def emit_json(payload: dict[str, Any], *, stream: bool = False) -> None:
    if stream:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def emit_error(
    message: str,
    *,
    code: str = "INVALID_ARGS",
    json_output: bool = False,
    stream: bool = False,
    exit_code: int = 2,
) -> int:
    if json_output:
        payload: dict[str, Any] = {"ok": False, "code": code, "message": message}
        if stream:
            payload = {"kind": "error", **payload}
        emit_json(payload, stream=stream)
    else:
        print(message, file=sys.stderr)
    return exit_code


def mask_overrides_for_output(overrides: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in overrides.items():
        spec = SPEC_BY_KEY.get(k)
        out[k] = mask_secret(v) if (spec is not None and spec.secret) else v
    return out
