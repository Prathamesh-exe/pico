#!/usr/bin/env python3
"""Pico - a small, effective terminal coding agent.

Main entry point. Run ``pico`` after installation, ``python pico.py`` from the
repository root, or ``uv run pico`` during development.
"""

from __future__ import annotations

import argparse
import getpass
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
from pico_core.workspace.codebase import CodebaseInfo, scan_workspace
from pico_core.config import (
    PROVIDER_PRESETS,
    Config,
    effective_provider_presets,
    load_config,
    normalize_provider,
    provider_preset,
)
from pico_core.credentials import (
    CredentialStoreError,
    ResolvedCredential,
    remove_provider_key,
    resolve_config_credential,
    resolve_provider_credential,
    store_provider_key,
    stored_provider_names,
)
from pico_core.errors import ConfigError, LLMError
from pico_core.providers.runtime import ModelRuntime
from pico_core.permissions import InteractiveApprover, PermissionManager
from pico_core.tui.repl import run_repl
from pico_core.repository_intelligence import RepositoryIntelligenceManager
from pico_core.sessions.manager import SessionManager, SessionError
from pico_core.telemetry import (
    Telemetry,
    initialize_telemetry,
    sanitize_value,
    shutdown_telemetry,
)
from pico_core.tools import build_default_registry
from pico_core.tui.ui import RichUI, can_encode, safe_text
from pico_core.updates import (
    UpdateError,
    UpdateService,
    detect_installation,
    uninstall_pico,
)

PROVIDER_LABELS = {name: preset.label for name, preset in PROVIDER_PRESETS.items()}
_STDLIB_GETPASS = getpass.getpass


def _prompt_secret(prompt: str) -> str:
    """Read a secret with hidden terminal input; support non-TTY pipes/tests."""
    original = _STDLIB_GETPASS
    if getpass.getpass is not original:
        return getpass.getpass(prompt)
    is_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    if is_tty:
        return getpass.getpass(prompt)
    line = sys.stdin.readline() if sys.stdin is not None else ""
    if line == "":
        raise EOFError
    return line.rstrip("\r\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pico",
        description=(
            "Pico - a small, effective terminal coding agent with BYOK support "
            "for OpenAI-compatible, OpenRouter, and OpenCode Go APIs."
        ),
        epilog=(
            "Management commands: pico update | pico update check | "
            "pico uninstall [--purge] | pico auth set|list|remove|status ..."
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
        help="Provider: openai, openrouter, or opencode-go.",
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
    parser.add_argument("--api-key", "--apikey", "--key", dest="api_key_arg", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--purge", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
    return parser


def _management_command(args: argparse.Namespace) -> tuple[str, str] | None:
    tokens = list(args.prompt or [])
    if not tokens:
        return None
    first = tokens[0].lower()
    if first == "update":
        if len(tokens) == 1:
            return ("update", "update")
        if len(tokens) == 2 and tokens[1].lower() == "check":
            return ("update", "check")
        return ("invalid", "update")
    if first == "uninstall":
        if len(tokens) == 1:
            return ("uninstall", "")
        return ("invalid", "uninstall")
    return None


def _management_config(args: argparse.Namespace) -> Config:
    try:
        workspace = _resolve_workspace(args.cwd)
        return load_config(workspace, explicit_path=args.config)
    except Exception:
        # Management commands must remain usable even if the current project has
        # an unrelated broken config file.
        return Config()


def _confirm_purge(paths: Any) -> bool:
    shown = [str(path) for path in paths]
    try:
        sys.stdout.write(
            "This will permanently delete Pico user configuration, credentials, sessions, "
            "user skills, and memory:\n"
            + "".join(f"  {path}\n" for path in shown)
            + "Project-level .pico/ files and your workspaces are not touched.\n"
            + "Type 'yes' to continue: "
        )
        sys.stdout.flush()
        answer = sys.stdin.readline().strip().lower()
    except Exception:
        return False
    return answer in {"yes", "y"}


def _run_management_command(
    args: argparse.Namespace, command: tuple[str, str]
) -> int:
    ui = RichUI(show_reasoning=False)
    kind, subcommand = command
    if kind == "invalid":
        ui.warn(
            "Usage: pico update [check]  |  pico uninstall [--purge]"
        )
        return 2
    config = _management_config(args)
    if kind == "update":
        service = UpdateService(config, ui=ui)
        try:
            if subcommand == "check":
                try:
                    check = service.check(force=True)
                except UpdateError as exc:
                    ui.warn(f"Update check failed: {exc}")
                    return 1
                if check.update_available:
                    ui.info(
                        f"Update available: Pico {check.latest_version} "
                        f"(installed {check.current_version}). Run `pico update` to upgrade."
                    )
                else:
                    ui.info(f"Pico {check.current_version} is up to date.")
                return 0
            result = service.update()
            if result.ok:
                ui.info(result.message)
            else:
                ui.warn(result.message)
            return 0 if result.ok else 1
        finally:
            service.close()
    installation = detect_installation()
    confirm = None
    if args.purge:
        confirm = (lambda _paths: True) if args.yes else _confirm_purge
    result = uninstall_pico(
        installation=installation,
        config=config,
        purge=bool(args.purge),
        confirm_purge=confirm,
    )
    if result.ok:
        ui.info(result.message)
        if result.removed_paths:
            ui.info("Removed: " + ", ".join(result.removed_paths))
        if result.preserved_paths:
            ui.info("Preserved: " + "; ".join(result.preserved_paths))
        if result.shell_files_updated:
            ui.info("Updated shell config: " + ", ".join(result.shell_files_updated))
    else:
        ui.warn(result.message)
    return 0 if result.ok else 1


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


_AUTH_USAGE = (
    "Usage: pico auth set <provider> | pico auth list | "
    "pico auth remove <provider> | pico auth status [provider]"
)


def _credential_source_label(source: str) -> str:
    return {
        "env": "environment",
        "dotenv": ".env",
        "auth_file": ".pico/auth.json",
        "explicit_config": "inline config",
        "config": "inline config",
    }.get(source, source)


def _credential_summary(config: Config, workspace: Path) -> str:
    try:
        credential = resolve_config_credential(config, workspace)
    except CredentialStoreError as exc:
        return f"credentials error: {exc}"
    if credential.found:
        return f"{config.api_key_env} is set ({_credential_source_label(credential.source)})"
    return f"{config.api_key_env} is missing"


def _auth_ui():
    return RichUI(show_reasoning=False)


def _auth_provider_name(raw: str, ui: RichUI) -> str | None:
    name = normalize_provider(raw)
    if not name or name == "telemetry":
        ui.warn("Provider name must be a non-empty provider name (not 'telemetry').")
        return None
    return name


def _run_auth_command(args: argparse.Namespace, tokens: list[str]) -> int:
    """Handle ``pico auth ...`` without touching config/provider requests."""
    ui = _auth_ui()
    if not tokens:
        ui.warn(_AUTH_USAGE)
        return 2
    subcommand = tokens[0].lower()
    rest = tokens[1:]
    if subcommand in {"-h", "--help", "help"}:
        ui.info(_AUTH_USAGE)
        return 0
    if subcommand not in {"set", "list", "remove", "status"}:
        ui.warn(_AUTH_USAGE)
        return 2
    try:
        workspace = _resolve_workspace(args.cwd)
    except ConfigError as exc:
        ui.error(str(exc))
        return 2

    if subcommand == "set":
        if len(rest) != 1:
            ui.warn("Usage: pico auth set <provider>")
            return 2
        provider = _auth_provider_name(rest[0], ui)
        if provider is None:
            return 2
        try:
            label = provider_preset(provider).label
        except ConfigError:
            label = provider
        try:
            key = _prompt_secret(f"API key for {label} ({provider}): ")
        except (KeyboardInterrupt, EOFError):
            ui.warn("Cancelled.")
            return 130
        if not isinstance(key, str) or not key.strip():
            ui.warn("API key cannot be empty.")
            return 2
        try:
            stored = store_provider_key(workspace, provider, key)
        except CredentialStoreError as exc:
            ui.error(f"Could not save credential: {exc}")
            return 1
        finally:
            key = ""
        ui.info(f"Saved credential for {stored} in .pico/auth.json.")
        return 0

    if subcommand == "remove":
        if len(rest) != 1:
            ui.warn("Usage: pico auth remove <provider>")
            return 2
        provider = _auth_provider_name(rest[0], ui)
        if provider is None:
            return 2
        try:
            removed = remove_provider_key(workspace, provider)
        except CredentialStoreError as exc:
            ui.error(f"Could not remove credential: {exc}")
            return 1
        if removed:
            ui.info(f"Removed stored credential for {provider}.")
        else:
            ui.info(f"No stored credential for {provider}.")
        return 0

    if subcommand == "list":
        if rest:
            ui.warn("Usage: pico auth list")
            return 2
        try:
            stored_names = stored_provider_names(workspace)
        except CredentialStoreError as exc:
            ui.error(f"Could not read stored credentials: {exc}")
            return 1
        config: Config | None = None
        try:
            config = load_config(
                workspace,
                explicit_path=args.config,
                overrides=_cli_overrides(args),
            )
        except ConfigError:
            config = None
        presets = effective_provider_presets(config) if config is not None else dict(PROVIDER_PRESETS)
        names: set[str] = {normalize_provider(name) for name in stored_names}
        if (
            config is not None
            and getattr(config, "_api_key_explicit", False)
            and isinstance(config.api_key, str)
            and config.api_key.strip()
        ):
            names.add(normalize_provider(config.provider))
        for name, preset in presets.items():
            if name in names:
                continue
            if preset.api_key_env and os.environ.get(preset.api_key_env, "").strip():
                names.add(name)
                continue
            if isinstance(preset.api_key, str) and preset.api_key.strip():
                names.add(name)
                continue
            try:
                probe = resolve_provider_credential(
                    provider=name,
                    provider_label=preset.label,
                    api_key_env=preset.api_key_env,
                    workspace=workspace,
                    env=os.environ,
                )
            except CredentialStoreError:
                probe = None
            if probe is not None and probe.found:
                names.add(name)
        if not names:
            ui.info("No provider credentials configured.")
            return 0
        stored_lookup = {normalize_provider(name) for name in stored_names}
        for name in sorted(names):
            preset = presets.get(name)
            label = preset.label if preset is not None else name
            env_name = preset.api_key_env if preset is not None else ""
            try:
                if (
                    config is not None
                    and normalize_provider(config.provider) == name
                    and getattr(config, "_api_key_explicit", False)
                    and isinstance(config.api_key, str)
                    and config.api_key.strip()
                ):
                    credential = ResolvedCredential(config.api_key.strip(), "explicit_config")
                elif preset is not None and isinstance(preset.api_key, str) and preset.api_key.strip():
                    credential = ResolvedCredential(preset.api_key.strip(), "explicit_config")
                else:
                    credential = resolve_provider_credential(
                        provider=name,
                        provider_label=label,
                        api_key_env=env_name,
                        workspace=workspace,
                        env=os.environ,
                    )
            except CredentialStoreError as exc:
                ui.warn(f"{name} ({label}): error ({exc})")
                continue
            if credential.found:
                detail = _credential_source_label(credential.source)
                if name in stored_lookup and credential.source != "auth_file":
                    detail += "; stored fallback present"
                ui.info(f"{name} ({label}): configured ({detail})")
            else:
                ui.info(f"{name} ({label}): not configured")
        return 0

    # status
    if len(rest) > 1:
        ui.warn("Usage: pico auth status [provider]")
        return 2
    config = None
    try:
        config = load_config(
            workspace,
            explicit_path=args.config,
            overrides=_cli_overrides(args),
        )
    except ConfigError as exc:
        if not rest:
            ui.error(str(exc))
            return 2
    provider = normalize_provider(rest[0]) if rest else config.provider  # type: ignore[union-attr]
    try:
        preset = provider_preset(provider, config=config)
    except ConfigError as exc:
        ui.error(str(exc))
        return 2
    env_name = preset.api_key_env
    explicit = False
    inline_key = None
    if config is not None and normalize_provider(config.provider) == provider:
        env_name = config.api_key_env or preset.api_key_env
        explicit = bool(getattr(config, "_api_key_explicit", config.api_key is not None if config.api_key else False))
        if explicit:
            inline_key = config.api_key
    if inline_key is None and isinstance(preset.api_key, str) and preset.api_key.strip():
        credential = ResolvedCredential(preset.api_key.strip(), "explicit_config")
    else:
        try:
            credential = resolve_provider_credential(
                provider=provider,
                provider_label=preset.label,
                api_key_env=env_name,
                workspace=workspace,
                config_api_key=inline_key,
                explicit_config_key=explicit,
                env=os.environ,
            )
        except CredentialStoreError as exc:
            ui.error(f"Could not read stored credentials: {exc}")
            return 1
    if credential.found:
        ui.info(
            f"{preset.label} ({provider}) credential is configured "
            f"({_credential_source_label(credential.source)})."
        )
        return 0
    env_hint = env_name or "the provider environment variable"
    ui.warn(
        f"{preset.label} API key is not configured.\n\n"
        f"Set {env_hint} or run:\npico auth set {provider}"
    )
    return 1


def _missing_key_notice(config: Config) -> str:
    preset = provider_preset(config.provider, config=config)
    env_name = config.api_key_env or preset.api_key_env
    return (
        f"No API key for {preset.label} ({config.provider}).\n"
        f"{preset.label} API key is not configured.\n\n"
        f"Set {env_name} or run:\npico auth set {config.provider}"
    )


def _print_model_options(config: Config | None = None) -> None:
    console = Console(highlight=False)
    presets = effective_provider_presets(config) if config is not None else PROVIDER_PRESETS
    for name, preset in presets.items():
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
    try:
        provider_label = provider_preset(config.provider, config=config).label
    except ConfigError:
        provider_label = PROVIDER_LABELS.get(config.provider, config.provider)
    model_value = f"{config.model}  ({provider_label})"
    rows = [
        ("model", model_value),
        ("workspace", f"{_pretty_path(workspace)}  ·  {file_count}  ·  {pico_status}"),
        (
            "mode",
            f"{'PLAN (read-only)' if plan_mode else 'ACT'}  ·  approvals: {config.approval}  ·  reasoning: {effort}",
        ),
        ("commands", "/help  /providers  /models  /apikey  /plan [task]  /todos  /status  /exit"),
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
    telemetry: Telemetry | None = None,
) -> None:
    key_status = _credential_summary(config, workspace)
    rows: list[tuple[str, str]] = [
        ("model", f"{config.model} ({config.provider})"),
        ("base_url", config.base_url),
        ("api_key", key_status),
        ("workspace", str(workspace)),
        ("mode", "PLAN (read-only)" if plan_mode else "ACT"),
        ("approvals", config.approval),
        ("files", f"{len(codebase.files)}{'+' if codebase.truncated else ''} discovered"),
        ("PICO.md", codebase.pico_md_path or "not found (optional)"),
    ]
    if telemetry is not None:
        if telemetry.active:
            telemetry_status = f"{telemetry.settings.provider} ({telemetry.settings.environment})"
        else:
            telemetry_status = telemetry.diagnostic or "disabled"
        rows.append(("telemetry", str(sanitize_value(telemetry_status))))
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

    if getattr(args, "api_key_arg", None) is not None:
        _auth_ui().warn(
            "API keys are not accepted as command-line arguments. "
            "Use `pico auth set <provider>` (hidden prompt) or set the provider "
            "API key environment variable."
        )
        return 2

    if args.prompt and str(args.prompt[0]).lower() == "auth":
        return _run_auth_command(args, [str(item) for item in args.prompt[1:]])

    if args.list_models:
        config = None
        try:
            config = load_config(
                _resolve_workspace(args.cwd),
                explicit_path=args.config,
                overrides=_cli_overrides(args),
            )
        except Exception:
            config = None
        _print_model_options(config)
        return 0
    if not args.check:
        management = _management_command(args)
        if management is not None:
            return _run_management_command(args, management)

    try:
        workspace = _resolve_workspace(args.cwd)
        config = load_config(workspace, explicit_path=args.config, overrides=_cli_overrides(args))
    except ConfigError as exc:
        _startup_error(str(exc), title="Configuration error")
        return 2

    ui = RichUI(show_reasoning=config.show_reasoning)
    try:
        telemetry = initialize_telemetry(config, workspace)
    except Exception:
        telemetry = None
    try:
        codebase = scan_workspace(workspace, ignore_dirs=config.extra_ignore_dirs)
    except Exception as exc:  # discovery should be resilient, but fail clearly if not
        shutdown_telemetry()
        _startup_error(f"Could not scan workspace {workspace}: {exc}", title="Workspace error")
        return 2

    plan_mode = bool(args.plan)

    if args.check:
        _print_check(ui, config, workspace, codebase, plan_mode, telemetry)
        shutdown_telemetry()
        return 0

    prompt_text = " ".join(args.prompt).strip()
    if prompt_text:
        try:
            credential = resolve_config_credential(config, workspace)
        except CredentialStoreError as exc:
            env_name = config.api_key_env
            ui.error(
                f"Could not read stored credentials: {exc}",
                hint=f"Fix or remove .pico/auth.json, or set {env_name}.",
            )
            return 2
        selected_preset = provider_preset(config.provider, config=config)
        if not credential.found and selected_preset.requires_api_key:
            ui.warn(_missing_key_notice(config))
            return 2
    if not prompt_text and not sys.stdin.isatty():
        _startup_error(
            "No prompt was provided and stdin is not an interactive terminal.",
            'Run a single task with: pico "your request"',
            title="Nothing to do",
        )
        return 2

    provider = None
    update_service: UpdateService | None = None
    try:
        approver = InteractiveApprover(ui)
        permissions = PermissionManager(config.approval, approver)
        provider = ModelRuntime(config, workspace)
        session_manager = SessionManager.create(
            workspace,
            metadata={
                "model": config.model,
                "provider": config.provider,
                "title": workspace.name or str(workspace),
            },
        )
        repository_intelligence = None
        if config.repository_intelligence:
            try:
                repository_intelligence = RepositoryIntelligenceManager(
                    workspace, config, provider=provider
                )
                repository_intelligence.startup(existing_files=codebase.files)
            except Exception:
                repository_intelligence = None
        agent = Agent(
            config=config,
            workspace=workspace,
            provider=provider,
            tools=build_default_registry(),
            permissions=permissions,
            ui=ui,
            codebase=codebase,
            plan_mode=plan_mode,
            session_manager=session_manager,
            repository_intelligence=repository_intelligence,
        )

        if prompt_text:
            expand_template = getattr(agent, "expand_prompt_template_command", None)
            if callable(expand_template):
                expanded_prompt = expand_template(prompt_text)
                if expanded_prompt is not None:
                    prompt_text = str(expanded_prompt)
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
        try:
            update_service = UpdateService(config, ui=ui)
            agent.update_service = update_service
            update_service.notify_if_available()
            update_service.start_background_check()
        except Exception:
            if update_service is not None:
                update_service.close()
            update_service = None
        return run_repl(agent, ui, update_service=update_service)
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
        if update_service is not None:
            update_service.close()
        if provider is not None:
            provider.close()
        shutdown_telemetry()


if __name__ == "__main__":
    raise SystemExit(main())
