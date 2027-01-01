"""First-class headless Agent-Native CLI (`run`, `doctor`, `config`, `jobs`, `models`, `storage`)."""

from __future__ import annotations

from cli.jobs import handle_jobs
from cli.models import handle_models
from cli.operations import handle_config, handle_doctor, handle_run, handle_storage
from cli.output import CliUsageError, argv_uses_stream, argv_wants_json, emit_error
from cli.parser import build_parser
from core.paths import WorkspacePaths, default_paths
from core.settings import SettingsManager

__all__ = ["run_cli"]


def run_cli(argv: list[str], *, paths: WorkspacePaths | None = None) -> int:
    ws = paths or default_paths()
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    wants_json = argv_wants_json(argv)
    wants_stream = argv_uses_stream(argv)
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.subcommand == "doctor":
            return handle_doctor(ws, settings, args)
        if args.subcommand == "config":
            return handle_config(ws, settings, args)
        if args.subcommand == "jobs":
            return handle_jobs(ws, settings, args)
        if args.subcommand == "models":
            return handle_models(ws, settings, args)
        if args.subcommand == "storage":
            return handle_storage(ws, settings, args)
        return handle_run(ws, settings, args)
    except CliUsageError as exc:
        return emit_error(
            exc.message,
            code=exc.code,
            json_output=wants_json,
            stream=wants_stream,
            exit_code=exc.exit_code,
        )
