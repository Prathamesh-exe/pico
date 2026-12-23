#!/usr/bin/env python3
"""Pico - a small, effective terminal coding agent.

Main entry point. Run ``pico`` after installation, ``python pico.py`` from the
repository root, or ``uv run pico`` during development.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from pico_core import __version__
from pico_core.agent import Agent
from pico_core.codebase import CodebaseInfo, scan_workspace
from pico_core.config import PROVIDER_PRESETS, Config, load_config, provider_preset
from pico_core.errors import ConfigError, LLMError
from pico_core.llm import create_provider
from pico_core.permissions import InteractiveApprover, PermissionManager
from pico_core.repl import run_repl
from pico_core.tools import build_default_registry
from pico_core.ui import RichUI, can_encode, safe_text

PROVIDER_LABELS = {name: preset.label for name, preset in PROVIDER_PRESETS.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pico",
        description=(
            "Pico - a small, effective terminal coding agent with BYOK support "
            "for OpenAI-compatible, Anthropic-compatible, and OpenRouter APIs."
        ),
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Task to run once and exit. Omit it to start interactive chat.",
    )
    parser.add_argument(
        "-C",
        "--cwd",
        metavar="DIR",
        help="Workspace directory (defaults to the current directory).",
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help="Extra JSON config file layered on top of project/user config.",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Model ID (see --list-models for built-in options).",
    )
    parser.add_argument(
        "--provider",
        help="Provider: openai, anthropic, or openrouter (aliases: openai-compatible, anthropic-compatible).",
    )
    parser.add_argument("--base-url", help="Override the API base URL (e.g. a proxy).")
    parser.add_argument(
        "--api-key-env",
        metavar="VAR",
        help="Environment/.env variable holding your provider API key.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List built-in model options for each provider and exit.",
    )
    parser.add_argument(
        "--approval",
        choices=["ask", "auto"],
        help="ask: prompt before edits/commands (default). auto: approve everything.",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Start in read-only Plan mode (investigate and build a todo plan).",
    )
    parser.add_argument(
        "--no-reasoning",
        action="store_true",
        help="Hide the model's reasoning stream (it is still requested).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and credentials, print the resolved setup, then exit.",
    )
    parser.add_argument("--version", action="version", version=f"pico {__version__}")
    return parser


def _startup_error(message: str, hint: str | None = None, *, title: str = "Error") -> None:
    console = Console(stderr=True, highlight=False)
    encoding = getattr(console.file, "encoding", None) or "utf-8"
    body = Text(safe_text(message, encoding), style="red")
    if hint:
        body.append("\n\n" + safe_text(hint, encoding), style="dim")
    console.print(
        Panel(
            body,
            title=title,
            title_align="left",
            border_style="red",
            box=box.ROUNDED if can_encode("╭─╮│╰╯", encoding) else box.ASCII,
            padding=(0, 1),
        )
    )


def _resolve_workspace(raw: str | None) -> Path:
    candidate = Path(raw).expanduser() if raw else Path.cwd()
    try:
        workspace = candidate.resolve()
    except OSError as exc:
        raise ConfigError(f"Could not resolve workspace {candidate}: {exc}") from exc
    if not workspace.exists():
        raise ConfigError(f"Workspace does not exist: {workspace}")
    if not workspace.is_dir():
        raise ConfigError(f"Workspace is not a directory: {workspace}")
    return workspace


def _pretty_path(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(Path.home().resolve())
    except (ValueError, OSError):
        return str(path)
    return "~" if rel.as_posix() == "." else f"~/{rel.as_posix()}"


def _missing_key_message(config: Config) -> tuple[str, str]:
    preset = provider_preset(config.provider)
    message = f"No {preset.label} API key found for {config.model}."
    hint = (
        f"Add your own API key to a .env file or the environment:\n\n"
        f"  <workspace>\\.env  (or ~/.config/pico/.env to use it in every project)\n"
        f"  {config.api_key_env}=your_api_key_here\n\n"
        "Workspace .env is checked first, then ~/.config/pico/.env. A real environment variable overrides both:\n"
        f'  PowerShell:  $env:{config.api_key_env} = "your_api_key_here"\n'
        f'  bash/zsh:    export {config.api_key_env}="your_api_key_here"\n\n'
        "Only the API key is read from .env; .env is gitignored and PICO_* settings in it are ignored.\n"
        f"Provider: {preset.label} ({config.provider})  ·  endpoint: {config.base_url}\n"
        "Run `pico --list-models` to see built-in models for each provider."
    )
    return message, hint


def _print_model_options() -> None:
    console = Console(highlight=False)
    for name, preset in PROVIDER_PRESETS.items():
        console.print()
        console.print(
            Text.assemble(
                (f"{name}", "bold"),
                (f"  {preset.label}  ·  default {preset.default_model}", "dim"),
            )
        )
        console.print(Text(f"  endpoint: {preset.base_url}  ·  key env: {preset.api_key_env}", style="dim"))
        for index, option in enumerate(preset.models, 1):
            console.print(f"  {index}. {option.id}  ·  {option.label}")
            console.print(
                f"     ctx {option.context_window:,}  ·  out {option.max_output_tokens:,}",
                style="dim",
            )


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["provider"] = args.provider
    if args.model:
        overrides["model"] = args.model
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.api_key_env:
        overrides["api_key_env"] = args.api_key_env
    if args.approval:
        overrides["approval"] = args.approval
    if args.no_reasoning:
        overrides["show_reasoning"] = False
    return overrides


def _print_banner(
    ui: RichUI,
    config: Config,
    workspace: Path,
    codebase: CodebaseInfo,
    plan_mode: bool,
) -> None:
    file_count = f"{len(codebase.files)}{'+' if codebase.truncated else ''} files"
    pico_status = f"{codebase.pico_md_path or 'PICO.md'} loaded" if codebase.pico_md else "no PICO.md"
    effort = config.reasoning_effort or "default"
    if not ui.show_reasoning:
        effort = f"{effort} (hidden)"
    provider_label = PROVIDER_LABELS.get(config.provider, config.provider)
    model_value = f"{config.model}  ({provider_label})"
    rows = [
        ("model", model_value),
        ("workspace", f"{_pretty_path(workspace)}  ·  {file_count}  ·  {pico_status}"),
        (
            "mode",
            f"{'PLAN (read-only)' if plan_mode else 'ACT'}  ·  approvals: {config.approval}  ·  reasoning: {effort}",
        ),
        ("commands", "/help  /models  /model  /plan [task]  /todos  /status  /clear  /exit"),
    ]
    ui.banner(
        title=f"pico {__version__}",
        subtitle="terminal coding agent",
        rows=rows,
        footer="Enter sends · Ctrl+C cancels a turn · Ctrl+D exits",
    )


def _print_check(
    ui: RichUI,
    config: Config,
    workspace: Path,
    codebase: CodebaseInfo,
    plan_mode: bool,
) -> None:
    rows: list[tuple[str, str]] = [
        ("model", f"{config.model} ({config.provider})"),
        ("base_url", config.base_url),
        ("api_key", f"{config.api_key_env} is set"),
        ("workspace", str(workspace)),
        ("mode", "PLAN (read-only)" if plan_mode else "ACT"),
        ("approvals", config.approval),
        ("files", f"{len(codebase.files)}{'+' if codebase.truncated else ''} discovered"),
        ("PICO.md", codebase.pico_md_path or "not found (optional)"),
    ]
    ui.print_kv(rows, title=f"pico {__version__} is ready")


def _print_unexpected(ui: RichUI, exc: BaseException) -> None:
    if os.environ.get("PICO_DEBUG"):
        ui.console.print_exception()
    else:
        ui.error(
            f"Unexpected error: {exc.__class__.__name__}: {exc}",
            hint="Set PICO_DEBUG=1 to see the traceback.",
        )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        _print_model_options()
        return 0

    try:
        workspace = _resolve_workspace(args.cwd)
        config = load_config(workspace, explicit_path=args.config, overrides=_cli_overrides(args))
    except ConfigError as exc:
        _startup_error(str(exc), title="Configuration error")
        return 2

    if config.resolved_api_key() is None:
        message, hint = _missing_key_message(config)
        _startup_error(message, hint, title="API key required")
        return 2

    ui = RichUI(show_reasoning=config.show_reasoning)
    try:
        codebase = scan_workspace(workspace, ignore_dirs=config.extra_ignore_dirs)
    except Exception as exc:  # discovery should be resilient, but fail clearly if not
        _startup_error(f"Could not scan workspace {workspace}: {exc}", title="Workspace error")
        return 2

    plan_mode = bool(args.plan)

    if args.check:
        _print_check(ui, config, workspace, codebase, plan_mode)
        return 0

    prompt_text = " ".join(args.prompt).strip()
    if not prompt_text and not sys.stdin.isatty():
        _startup_error(
            "No prompt was provided and stdin is not an interactive terminal.",
            'Run a single task with: pico "your request"',
            title="Nothing to do",
        )
        return 2

    provider = None
    try:
        approver = InteractiveApprover(ui)
        permissions = PermissionManager(config.approval, approver)
        provider = create_provider(config, on_retry=ui.on_retry)
        agent = Agent(
            config=config,
            workspace=workspace,
            provider=provider,
            tools=build_default_registry(),
            permissions=permissions,
            ui=ui,
            codebase=codebase,
            plan_mode=plan_mode,
        )

        if prompt_text:
            try:
                result = agent.run_turn(prompt_text)
            except KeyboardInterrupt:
                ui.warn("Cancelled.")
                return 130
            except LLMError as exc:
                ui.error(str(exc), hint=exc.hint)
                return 1
            except Exception as exc:
                _print_unexpected(ui, exc)
                return 1
            if result.stop_reason == "cancelled":
                ui.warn("Cancelled.")
                return 130
            return 0 if result.stop_reason == "complete" else 1

        _print_banner(ui, config, workspace, codebase, plan_mode)
        return run_repl(agent, ui)
    except KeyboardInterrupt:
        ui.info("Bye.")
        return 130
    except LLMError as exc:
        ui.error(str(exc), hint=exc.hint)
        return 1
    except Exception as exc:
        _print_unexpected(ui, exc)
        return 1
    finally:
        if provider is not None:
            provider.close()


if __name__ == "__main__":
    raise SystemExit(main())
