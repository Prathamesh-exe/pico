"""Interactive terminal chat loop (prompt_toolkit + Rich)."""

from __future__ import annotations

import os
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style

from ..agent import Agent
from ..config import (
    apply_provider_preset,
    effective_provider_presets,
    find_model_provider,
    model_option,
    normalize_provider,
    provider_preset,
)
from ..credentials import CredentialStoreError, resolve_config_credential
from ..sessions.compaction import CompactionError
from ..errors import ConfigError, LLMError, SkillError
from ..providers.runtime import ModelRuntime
from ..workspace.memory import DurableMemoryError
from ..sessions.manager import SessionError
from ..workspace.skills import format_skill_invocation
from .ui import RichUI
from ..updates import UpdateError, UpdateService

HELP_ROWS: list[tuple[str, str]] = [
    ("/help", "Show this help"),
    ("/reload", "Reload skills, prompt templates, and AGENTS.md instructions"),
    ("/providers [name|number]", "List providers or switch provider"),
    ("/models [number|id|provider]", "List models or select model options"),
    ("/model [number|id]", "Show or switch the current model"),
    ("/apikey [key|clear]", "Show or set the provider API key for this session"),
    ("/skill:<name> [arguments]", "Load a skill's instructions and send the request"),
    ("/plan", "Toggle read-only Plan mode"),
    ("/plan on|off", "Enable or disable Plan mode"),
    ("/plan <task>", "Enter Plan mode and run <task>"),
    ("/act", "Switch to Act mode"),
    ("/todos", "Show the current todo list"),
    ("/status", "Show model, mode, context, and approval info"),
    ("/new", "Create a new session"),
    ("/sessions", "List saved sessions"),
    ("/resume [number|id]", "Resume a saved session"),
    ("/tree [number|id]", "Show session branches or switch branch point"),
    ("/fork", "Fork the current branch into a new session"),
    ("/session", "Show current session information"),
    ("/compact", "Summarize old conversation with an LLM checkpoint"),
    ("/update [check|dismiss]", "Update Pico, check for a newer release, or dismiss its notice"),
    ("/memory", "Show durable project memory files and status"),
    ("/memory save [--file name] <text>", "Explicitly save a durable memory note"),
    ("/memory search <query>", "Search durable project memory"),
    ("/init", "Initialize repository intelligence if missing"),
    ("/map [status|refresh]", "Generate the repository map or check/refresh it"),
    ("/clear", "Clear or replace the current conversation session"),
    ("/approval [ask|auto]", "Show or change the approval policy"),
    ("/exit, /quit", "Leave Pico (Ctrl+D also works)"),
]


def default_history_path() -> Path:
    override = os.environ.get("PICO_HISTORY")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "pico" / "history"


def _run_turn(agent: Agent, ui: RichUI, text: str) -> None:
    try:
        credential = resolve_config_credential(agent.config, agent.workspace)
    except CredentialStoreError as exc:
        env_name = agent.config.api_key_env
        ui.error(
            f"Could not read stored credentials: {exc}",
            hint=f"Fix or remove .pico/auth.json, or set {env_name}.",
        )
        return
    if not credential.found:
        preset = provider_preset(agent.config.provider, config=agent.config)
        env_name = agent.config.api_key_env
        ui.warn(
            f"No API key for {preset.label} ({agent.config.provider}). "
            f"{preset.label} API key is not configured. "
            f"Set {env_name} or run `pico auth set {agent.config.provider}`; "
            "use /apikey <key> to set it for this session or /providers to switch."
        )
        return
    try:
        result = agent.run_turn(text)
        if result.stop_reason == "cancelled":
            ui.warn("Cancelled.")
    except LLMError as exc:
        ui.error(str(exc), hint=exc.hint)
    except Exception as exc:  # keep the REPL alive on unexpected failures
        if os.environ.get("PICO_DEBUG"):
            ui.console.print_exception()
        else:
            ui.error(
                f"Unexpected error: {exc.__class__.__name__}: {exc}",
                hint="Set PICO_DEBUG=1 to see the traceback.",
            )


def _prompt_template_registry(agent: Agent) -> Any | None:
    registry = getattr(agent, "prompt_templates", None)
    if registry is None:
        resources = getattr(agent, "resources", None)
        registry = getattr(resources, "template_registry", None)
    return registry


def _help_rows(agent: Agent) -> list[tuple[str, str]]:
    rows = list(HELP_ROWS)
    registry = _prompt_template_registry(agent)
    if registry is not None:
        try:
            if not getattr(registry, "initialized", False):
                registry.refresh()
            templates = registry.all_templates()
        except Exception:
            templates = ()
        for template in templates:
            usage = f"/{template.name}"
            if template.argument_hint:
                usage += f" {template.argument_hint}"
            rows.append((usage, template.description or "Prompt template"))
    return rows


def _show_providers(agent: Agent, ui: RichUI) -> None:
    rows: list[tuple[str, str]] = []
    for index, (name, preset) in enumerate(effective_provider_presets(agent.config).items(), 1):
        current = "  ·  current" if name == agent.config.provider else ""
        rows.append(
            (
                f"{index}.",
                f"{name}  ·  {preset.label}  ·  default {preset.default_model}{current}",
            )
        )
    ui.print_kv(rows, title="Providers")
    ui.info("Choose a number or use /providers <name|number>.")


def _ask_summarize_branch(ui: RichUI, abandoned_count: int) -> bool:
    """Offer branch summarization before navigating away from entries."""
    ask = getattr(ui, "prompt_choice", None)
    if ask is None:
        return False
    try:
        answer = ask(
            f"Summarize the {abandoned_count} abandoned branch entr"
            f"{'y' if abandoned_count == 1 else 'ies'} before navigating? [y/N]: "
        )
    except Exception:
        return False
    return str(answer or "").strip().lower() in {"y", "yes", "summarize"}


def _ask_choice(ui: RichUI, prompt: str, count: int) -> int | None:
    ask = getattr(ui, "prompt_choice", None)
    if ask is None:
        return None
    while True:
        answer = ask(prompt)
        if answer is None:
            return None
        value = str(answer).strip().lower()
        if value in {"", "q", "quit", "cancel", "n", "no"}:
            return None
        if value.isdigit():
            index = int(value)
            if 1 <= index <= count:
                return index
        ui.warn(f"Choose a number from 1 to {count}, or press Enter to cancel.")


def _choose_provider(agent: Agent, ui: RichUI) -> None:
    presets = effective_provider_presets(agent.config)
    index = _ask_choice(
        ui,
        f"Choose provider [1-{len(presets)}, Enter to cancel]: ",
        len(presets),
    )
    if index is not None:
        _switch_provider(agent, ui, str(index))


def _choose_model(agent: Agent, ui: RichUI) -> None:
    preset = provider_preset(agent.config.provider, config=agent.config)
    index = _ask_choice(
        ui,
        f"Choose model [1-{len(preset.models)}, Enter to cancel]: ",
        len(preset.models),
    )
    if index is not None:
        _select_model(agent, ui, str(index))


def _show_models(agent: Agent, ui: RichUI, provider: str | None = None) -> None:
    try:
        preset = provider_preset(provider or agent.config.provider, config=agent.config)
    except ConfigError as exc:
        ui.warn(str(exc))
        return
    rows: list[tuple[str, str]] = []
    for index, option in enumerate(preset.models, 1):
        current = (
            "  ·  current"
            if preset.name == agent.config.provider and option.id == agent.config.model
            else ""
        )
        rows.append(
            (
                f"{index}.",
                f"{option.id}  ·  {option.label}  ·  "
                f"ctx {option.context_window:,}  ·  out {option.max_output_tokens:,}{current}",
            )
        )
    ui.print_kv(rows, title=f"Models · {preset.name}")
    ui.info(f"Choose 1-{len(preset.models)} or use /model <model-id>.")


def _switch_provider(
    agent: Agent, ui: RichUI, selection: str, *, model: str | None = None
) -> str | None:
    raw = selection.strip().lower()
    if not raw:
        _show_providers(agent, ui)
        return None
    presets = effective_provider_presets(agent.config)
    if raw.isdigit():
        names = list(presets)
        index = int(raw)
        if not 1 <= index <= len(names):
            ui.warn(f"Unknown provider number {raw}. Use /providers to see options.")
            return None
        name = names[index - 1]
    else:
        name = normalize_provider(raw)
    if name not in presets:
        ui.warn(
            f"Unknown provider {selection!r}. Use /providers to see options: "
            f"{', '.join(presets)}."
        )
        return None
    try:
        preset = apply_provider_preset(agent.config, name, model=model)
        new_provider = ModelRuntime(agent.config, agent.workspace)
    except ConfigError as exc:
        ui.warn(str(exc))
        return None
    old_provider = agent.provider
    agent.provider = new_provider
    try:
        old_provider.close()
    except Exception:
        pass
    ui.info(
        f"Provider set to {preset.name} ({preset.label}). Model: {agent.config.model}."
    )
    agent.mark_session_state_dirty()
    try:
        credential = resolve_config_credential(agent.config, agent.workspace)
        missing = not credential.found
        credential_error = None
    except CredentialStoreError as exc:
        missing = False
        credential_error = str(exc)
    if credential_error is not None:
        ui.warn(f"Could not read stored credentials: {credential_error}")
    elif missing:
        ui.warn(
            f"No API key for {preset.label} ({preset.name}). "
            f"Set {agent.config.api_key_env} or run `pico auth set {preset.name}`; "
            "use /apikey <key> to set it for this session."
        )
    return preset.name


def _select_model(agent: Agent, ui: RichUI, selector: str) -> None:
    value = selector.strip()
    preset = provider_preset(agent.config.provider, config=agent.config)
    option = None
    if value.isdigit():
        index = int(value)
        if 1 <= index <= len(preset.models):
            option = preset.models[index - 1]
        else:
            ui.warn(
                f"Unknown model number {value}. Use /models to see options "
                f"(1-{len(preset.models)})."
            )
            return
    else:
        option = model_option(value, preset.name, config=agent.config)
        if option is None:
            other_provider = find_model_provider(value, config=agent.config)
            if other_provider is not None:
                _switch_provider(agent, ui, other_provider, model=value)
                return
            agent.config.model = value
            agent.mark_session_state_dirty()
            ui.info(f"Model set to {agent.config.model}. Use /clear to start a fresh session.")
            return
    agent.config.model = option.id
    agent.mark_session_state_dirty()
    ui.info(f"Model set to {option.id}  ·  {option.label}. Use /clear to start a fresh session.")


def _repository_manager_for_command(agent: Agent, ui: RichUI) -> Any | None:
    if not getattr(agent.config, "repository_intelligence", False):
        ui.warn(
            "Repository intelligence is disabled. Enable `repository_intelligence` "
            "in config to use /init or /map."
        )
        return None
    manager = agent.ensure_repository_intelligence()
    if manager is None:
        ui.warn("Repository intelligence is unavailable for this workspace.")
        return None
    return manager


def _report_repository_mapping(ui: RichUI, result: Any, *, initialized: bool = False) -> None:
    shown_warnings = list(dict.fromkeys(str(item) for item in result.warnings if str(item)))
    if result.action == "already-initialized":
        ui.info(
            "Repository intelligence is already initialized. "
            "Use /map to regenerate it or /map refresh to update affected modules."
        )
        return
    if result.action == "up-to-date":
        ui.info("Repository map is up to date.")
        return
    if not result.ok:
        detail = shown_warnings[0] if shown_warnings else "unknown error"
        ui.warn(f"Repository map {result.action} failed: {detail}")
    elif initialized:
        ui.info(
            f"Repository intelligence initialized: {len(result.modules)} module(s), "
            f"{result.files_scanned} files scanned in {result.duration_ms:.0f} ms "
            f"({result.llm_calls} LLM call(s), {result.files_read_by_agents} file(s) inspected)."
        )
    elif result.action == "refreshed":
        names = ", ".join(result.refreshed_modules) or "none"
        ui.info(
            f"Refreshed {len(result.refreshed_modules)} module(s) ({names}) in "
            f"{result.duration_ms:.0f} ms ({result.llm_calls} LLM call(s), "
            f"{result.files_read_by_agents} file(s) inspected)."
        )
    else:
        ui.info(
            f"Repository map generated: {len(result.modules)} module(s), "
            f"{result.files_scanned} files scanned in {result.duration_ms:.0f} ms "
            f"({result.llm_calls} LLM call(s), {result.files_read_by_agents} file(s) inspected)."
        )
    for warning in shown_warnings[:4]:
        ui.warn(warning)
    if len(shown_warnings) > 4:
        ui.warn(f"... and {len(shown_warnings) - 4} more repository map warning(s).")


def _show_repository_status(agent: Agent, ui: RichUI, manager: Any) -> None:
    status = manager.status()
    if not status.get("enabled"):
        ui.warn("Repository intelligence is disabled.")
        return
    initialized = bool(status.get("initialized"))
    stale = list(status.get("staleModules") or [])
    state_label = "not initialized"
    if initialized:
        state_label = "ready (stale modules)" if stale else "ready"
    rows: list[tuple[str, str]] = [
        ("state", state_label),
        ("workspace", str(status.get("workspace") or agent.workspace)),
        ("router", f"{status.get('routerPath')} ({'loaded' if status.get('routerPresent') else 'missing'})"),
        ("index", f"{status.get('indexPath')} ({'loaded' if status.get('indexLoaded') else 'missing'})"),
        ("modules", f"{status.get('moduleCount', 0)}" + (
            "  ·  " + ", ".join(status.get("modules") or []) if status.get("modules") else ""
        )),
        ("files indexed", str(status.get("filesIndexed", 0))),
    ]
    git = status.get("git")
    if isinstance(git, dict):
        if git.get("isGit"):
            rows.append(
                (
                    "git",
                    f"{git.get('branch') or 'detached'} @ {str(git.get('head') or '')[:12] or 'uncommitted'}"
                    f" ({'dirty' if git.get('dirty') else 'clean'})",
                )
            )
        else:
            rows.append(("git", "not a git repository"))
    rows.append(("stale modules", ", ".join(stale) if stale else "none"))
    if status.get("needsRemap"):
        rows.append(("new files", "unmapped structural changes detected; run /map refresh"))
    rows.append(("last mapped", str(status.get("generatedAt") or "n/a")))
    context_tokens = getattr(agent.config, "repository_intelligence_context_tokens", 0)
    rows.append(("context budget", f"up to ~{context_tokens} tokens when relevant"))
    last_mapping = status.get("lastMapping")
    if isinstance(last_mapping, dict):
        rows.append(
            (
                "last operation",
                f"{last_mapping.get('action')}  ·  {last_mapping.get('durationMs', 0)} ms  ·  "
                f"{last_mapping.get('llmCalls', 0)} LLM call(s)",
            )
        )
    startup_ms = status.get("lastStartupMs")
    if isinstance(startup_ms, (int, float)):
        rows.append(("startup check", f"{startup_ms:.1f} ms (no LLM calls)"))
    ui.print_kv(rows, title="Repository map")
    if status.get("loadError"):
        ui.warn(f"Repository index error: {status['loadError']}")
    for warning in list(status.get("warnings") or [])[:4]:
        ui.warn(str(warning))
    if not initialized:
        ui.info("Run /init or /map to create repository intelligence.")


def _handle_command(
    agent: Agent,
    ui: RichUI,
    text: str,
    *,
    update_service: UpdateService | None = None,
) -> tuple[str, str | None]:
    """Handle a slash command.

    Returns ``("handled", None)``, ``("exit", None)``, or ``("send", prompt)``
    when the command should also start an agent turn (``/plan <task>``).
    """
    parts = text.split(maxsplit=1)
    raw_command = parts[0]
    command = raw_command.lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in {"/exit", "/quit"}:
        return "exit", None

    if command == "/help":
        ui.print_kv(_help_rows(agent), title="Commands")
        return "handled", None

    if command == "/reload":
        if argument:
            ui.warn("Usage: /reload")
            return "handled", None
        reloader = getattr(agent, "reload_resources", None)
        if not callable(reloader):
            ui.warn("Resource reloading is unavailable for this session.")
            return "handled", None
        try:
            snapshot = reloader()
        except Exception as exc:
            ui.warn(f"Resource reload failed: {exc.__class__.__name__}: {exc}")
            return "handled", None
        skills = tuple(getattr(snapshot, "skills", ()) or ())
        templates = tuple(getattr(snapshot, "prompt_templates", ()) or ())
        agents_files = tuple(getattr(snapshot, "agents_files", ()) or ())
        diagnostics = tuple(getattr(snapshot, "diagnostics", ()) or ())
        ui.info(
            f"Reloaded resources: {len(skills)} skill(s), {len(templates)} prompt template(s), "
            f"{len(agents_files)} AGENTS.md file(s)."
        )
        for diagnostic in diagnostics:
            ui.warn(f"Resource warning: {diagnostic}")
        return "handled", None

    if command == "/skill" or command.startswith("/skill:"):
        raw_name = raw_command.split(":", 1)[1].strip() if ":" in raw_command else ""
        if not raw_name:
            ui.warn("Usage: /skill:<name> [arguments]")
            return "handled", None
        if not getattr(agent.config, "skills_enabled", True):
            ui.warn("Skills are disabled. Enable `skills_enabled` to use /skill:<name>.")
            return "handled", None
        registry = getattr(agent, "skills", None)
        if registry is None:
            ui.warn("Skill system is unavailable for this session.")
            return "handled", None
        try:
            agent.refresh_skills()
            skill = registry.resolve(raw_name)
            instructions = registry.load_instructions(skill.name)
            prompt = format_skill_invocation(skill, instructions, argument)
        except SkillError as exc:
            ui.warn(str(exc))
            return "handled", None
        except Exception as exc:
            ui.warn(f"Could not load skill {raw_name!r}: {exc}")
            return "handled", None
        ui.info(f"Loaded skill `{skill.name}` from {skill.display_path}.")
        return "send", prompt

    if command == "/update":
        service = update_service or getattr(agent, "update_service", None)
        owned_service = False
        if service is None:
            try:
                service = UpdateService(agent.config, ui=ui)
                owned_service = True
            except Exception as exc:
                ui.warn(f"Update system is unavailable: {exc}")
                return "handled", None
        try:
            subcommand = argument.strip().lower()
            if subcommand in {"", "now", "install"}:
                result = service.update()
                if result.ok:
                    ui.info(result.message)
                else:
                    ui.warn(result.message)
            elif subcommand == "check":
                try:
                    check = service.check(force=True)
                except UpdateError as exc:
                    ui.warn(f"Update check failed: {exc}")
                    return "handled", None
                if check.update_available:
                    ui.info(
                        f"Update available: Pico {check.latest_version} "
                        f"(installed {check.current_version}). Run /update to upgrade PICO."
                    )
                else:
                    ui.info(f"Pico {check.current_version} is up to date.")
            elif subcommand in {"dismiss", "ignore"}:
                version = service.dismiss()
                if version is None:
                    ui.info("No update notification to dismiss.")
                else:
                    ui.info(f"Dismissed update notification for Pico {version}.")
            else:
                ui.warn("Usage: /update [check|dismiss]")
        except UpdateError as exc:
            ui.warn(f"Update failed: {exc}")
        except Exception as exc:
            ui.warn(f"Update failed: {exc.__class__.__name__}: {exc}")
        finally:
            if owned_service:
                service.close()
        return "handled", None

    if command == "/memory":
        manager = getattr(agent, "memory", None)
        if manager is None or not getattr(agent.config, "memory_enabled", True):
            ui.warn("Durable memory is disabled. Enable `memory_enabled` to use /memory.")
            return "handled", None
        parts_sub = argument.split(maxsplit=1)
        subcommand = parts_sub[0].lower() if parts_sub else ""
        rest = parts_sub[1].strip() if len(parts_sub) > 1 else ""
        if subcommand in {"", "list", "status"}:
            status = manager.status()
            if not status.get("fileCount") and not status.get("indexPresent"):
                ui.info("No durable memory saved yet. Use /memory save <text>.")
                return "handled", None
            rows = []
            for info in status.get("files", []):
                rows.append(
                    (
                        str(info.get("name")),
                        f"{info.get('entries', 0)} entries  ·  {info.get('size', 0)} B  ·  "
                        f"{info.get('displayPath')}",
                    )
                )
            if not rows:
                rows.append(("index.md", "Memory index only; no memory files yet."))
            ui.print_kv(rows, title="Durable memory")
            ui.info(
                f"Memory directory: {status.get('path')}  ·  Read files with read_file; "
                "edit Markdown files directly to maintain them."
            )
            return "handled", None
        if subcommand == "save":
            file_name = "notes.md"
            text = rest
            if rest.startswith("--file ") or rest.startswith("--to "):
                save_parts = rest.split(maxsplit=2)
                if len(save_parts) < 3 or not save_parts[2].strip():
                    ui.warn("Usage: /memory save [--file name] <text>")
                    return "handled", None
                try:
                    file_name = manager.resolve_file(save_parts[1])
                except DurableMemoryError as exc:
                    ui.warn(str(exc))
                    return "handled", None
                text = save_parts[2].strip()
            if not text:
                ui.warn("Usage: /memory save [--file name] <text>")
                return "handled", None
            try:
                result = manager.save(text, file_name=file_name)
            except DurableMemoryError as exc:
                ui.warn(str(exc))
                return "handled", None
            except Exception as exc:
                ui.warn(f"Memory save failed: {exc}")
                return "handled", None
            if result.duplicate:
                ui.info(f"Memory note already exists in {result.duplicate_of}.")
            else:
                ui.info(f"Saved memory note to {result.display_path}.")
            return "handled", None
        if subcommand == "search":
            if not rest:
                ui.warn("Usage: /memory search <query>")
                return "handled", None
            try:
                matches = manager.search(rest)
            except DurableMemoryError as exc:
                ui.warn(str(exc))
                return "handled", None
            except Exception as exc:
                ui.warn(f"Memory search failed: {exc}")
                return "handled", None
            if not matches:
                ui.info("No matching durable memory.")
                return "handled", None
            rows = [
                (f"{match.display_path}:{match.line_number}", match.text)
                for match in matches[:8]
            ]
            ui.print_kv(rows, title="Memory search")
            if len(matches) > 8:
                ui.info(f"Showing 8 of {len(matches)} matches.")
            return "handled", None
        ui.warn("Usage: /memory [list|search <query>|save [--file name] <text>]")
        return "handled", None

    if command in {"/providers", "/provider"}:
        if not argument:
            _show_providers(agent, ui)
            _choose_provider(agent, ui)
        else:
            _switch_provider(agent, ui, argument.split()[0])
            if agent.config.provider:
                _show_models(agent, ui)
        return "handled", None

    if command in {"/apikey", "/key"}:
        if not argument:
            preset = provider_preset(agent.config.provider, config=agent.config)
            try:
                credential = resolve_config_credential(agent.config, agent.workspace)
                status = (
                    f"set ({credential.source})" if credential.found else "not set"
                )
            except CredentialStoreError as exc:
                status = f"error ({exc})"
            ui.info(
                f"API key for {preset.name} ({preset.label}): {status}  \u00b7  "
                f"env: {agent.config.api_key_env}  \u00b7  endpoint: {agent.config.base_url}"
            )
        elif argument.strip().lower() in {"clear", "unset", "none"}:
            agent.config.api_key = None
            try:
                setattr(agent.config, "_api_key_explicit", False)
            except Exception:
                pass
            ui.info(f"API key cleared for {agent.config.provider}.")
        else:
            value = argument.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1].strip()
            if not value:
                ui.warn("API key cannot be empty. Use /apikey <key> or /apikey clear.")
            else:
                agent.config.api_key = value
                try:
                    setattr(agent.config, "_api_key_explicit", True)
                except Exception:
                    pass
                ui.info(
                    f"API key updated for {agent.config.provider} "
                    "(session only, not saved to disk)."
                )
        return "handled", None

    if command == "/models":
        if not argument:
            _show_models(agent, ui)
            _choose_model(agent, ui)
            return "handled", None
        tokens = argument.split()
        first = tokens[0]
        provider_name = normalize_provider(first)
        if not first.isdigit() and provider_name in effective_provider_presets(agent.config):
            _switch_provider(agent, ui, provider_name)
            if len(tokens) > 1:
                _select_model(agent, ui, tokens[1])
            else:
                _show_models(agent, ui)
                _choose_model(agent, ui)
        else:
            _select_model(agent, ui, argument)
        return "handled", None

    if command == "/plan":
        lowered = argument.lower()
        if lowered in {"on", "off"}:
            agent.set_plan_mode(lowered == "on")
            ui.info(
                "Plan mode on (read-only). I'll investigate and build a todo plan; use /act to execute it."
                if agent.plan_mode
                else "Act mode on. Edits and commands can run after your approval."
            )
            return "handled", None
        if argument:
            agent.set_plan_mode(True)
            ui.info("Plan mode on (read-only). Investigating and building a todo plan.")
            return "send", argument
        agent.set_plan_mode(not agent.plan_mode)
        ui.info(
            "Plan mode on (read-only). I'll investigate and build a todo plan; use /act to execute it."
            if agent.plan_mode
            else "Act mode on. Edits and commands can run after your approval."
        )
        return "handled", None

    if command == "/act":
        agent.set_plan_mode(False)
        ui.info("Act mode on. Edits and commands can run after your approval.")
        return "handled", None

    if command == "/todos":
        if agent.plan.items:
            ui.render_todos(agent.plan)
        else:
            ui.info("No todos yet. Use /plan <task> or ask Pico to plan a multi-step task.")
        return "handled", None

    if command == "/status":
        grants = ", ".join(sorted(agent.permissions.session_allowed)) or "none"
        try:
            api_key_status = (
                "set"
                if resolve_config_credential(agent.config, agent.workspace).found
                else "missing"
            )
        except CredentialStoreError:
            api_key_status = "error"
        rows = [
            ("model", agent.config.model),
            ("provider", agent.config.provider),
            ("api_key", f"{agent.config.api_key_env} ({api_key_status})"),
            ("base_url", agent.config.base_url),
            ("workspace", str(agent.workspace)),
            ("mode", "PLAN (read-only)" if agent.plan_mode else "ACT"),
            ("approvals", f"{agent.permissions.policy} (session grants: {grants})"),
            ("todos", f"{agent.plan.completed}/{agent.plan.total} completed"),
            ("messages", str(agent.context.message_count)),
            (
                "context",
                f"~{agent.context.last_estimated_tokens:,} tokens estimated on the last request"
                + (
                    f"; {agent.context.last_omitted_turns} earlier turn(s) trimmed"
                    if agent.context.last_omitted_turns
                    else ""
                ),
            ),
            ("reasoning", agent.config.reasoning_effort or "default"),
        ]
        ui.print_kv(rows, title="Status")
        return "handled", None

    if command == "/clear":
        agent.reset()
        ui.info("Conversation, todos, and session grants cleared.")
        return "handled", None

    if command == "/new":
        try:
            manager = agent.new_session()
        except SessionError as exc:
            ui.warn(str(exc))
            return "handled", None
        ui.info(f"Started new session {manager.session_id}.")
        return "handled", None

    if command == "/session":
        info = agent.session_info()
        if info.get("sessionId") is None:
            ui.warn("No active persistent session.")
            return "handled", None
        metadata = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
        rows = [
            ("session", str(info.get("sessionId"))),
            ("path", str(info.get("path") or "n/a")),
            ("workspace", str(info.get("workspace") or agent.workspace)),
            ("leaf", str(info.get("leafId") or "n/a")),
            ("entries", f"{info.get('entryCount', 0)} ({info.get('branchLength', 0)} on active branch)"),
            ("created", str(info.get("createdAt") or "n/a")),
            ("updated", str(info.get("updatedAt") or "n/a")),
            ("model", str(metadata.get("model") or agent.config.model)),
            ("provider", str(metadata.get("provider") or agent.config.provider)),
        ]
        ui.print_kv(rows, title="Session")
        if info.get("warnings"):
            ui.warn("Session warnings: " + "; ".join(str(w) for w in info["warnings"][:3]))
        return "handled", None

    if command == "/sessions":
        sessions = agent.list_sessions()
        if not sessions:
            ui.info("No saved sessions.")
            return "handled", None
        rows = []
        for index, item in enumerate(sessions, 1):
            title = item.title or "(untitled)"
            rows.append(
                (
                    f"{index}.",
                    f"{item.session_id}  ·  {title}  ·  {item.model or 'n/a'}  ·  "
                    f"{item.entry_count} entries  ·  updated {item.updated_at}",
                )
            )
        ui.print_kv(rows, title="Sessions")
        ui.info("Use /resume <number|id> to open a saved session.")
        return "handled", None

    if command == "/resume":
        sessions = agent.list_sessions()
        if not sessions:
            ui.info("No saved sessions.")
            return "handled", None
        selected = None
        if argument:
            if argument.isdigit():
                index = int(argument)
                if 1 <= index <= len(sessions):
                    selected = sessions[index - 1]
                else:
                    ui.warn(f"Unknown session number {argument}. Use /sessions to see options.")
                    return "handled", None
            else:
                selected = next((item for item in sessions if item.session_id == argument), None)
                if selected is None:
                    ui.warn(f"Unknown session id {argument!r}. Use /sessions to see options.")
                    return "handled", None
        else:
            rows = [
                (
                    f"{index}.",
                    f"{item.session_id}  ·  {item.title or '(untitled)'}  ·  updated {item.updated_at}",
                )
                for index, item in enumerate(sessions, 1)
            ]
            ui.print_kv(rows, title="Sessions")
            index = _ask_choice(
                ui,
                f"Choose session [1-{len(sessions)}, Enter to cancel]: ",
                len(sessions),
            )
            if index is None:
                return "handled", None
            selected = sessions[index - 1]
        try:
            manager = agent.resume_session(selected.session_id)
        except SessionError as exc:
            ui.warn(str(exc))
            return "handled", None
        ui.info(f"Resumed session {manager.session_id}.")
        return "handled", None

    if command == "/fork":
        try:
            manager = agent.fork_session()
        except SessionError as exc:
            ui.warn(str(exc))
            return "handled", None
        ui.info(f"Forked current branch into new session {manager.session_id}.")
        return "handled", None

    if command == "/compact":
        try:
            entry = agent.compact_session()
        except KeyboardInterrupt:
            ui.warn("Compaction cancelled. Original conversation history is unchanged.")
            return "handled", None
        except (SessionError, CompactionError) as exc:
            ui.warn(str(exc))
            return "handled", None
        if entry is None:
            ui.info("Nothing to compact.")
        else:
            ui.info(f"Conversation compacted into a summary ({entry.id}).")
        return "handled", None

    if command == "/tree":
        manager = agent.session_manager
        if manager is None:
            ui.warn("No active persistent session.")
            return "handled", None
        entries = [entry for entry in manager.order_entries() if not entry.is_leaf_marker]
        branch_ids = {entry.id for entry in manager.get_branch()}
        rows = []
        mapped: dict[int, str] = {}
        for index, entry in enumerate(entries, 1):
            mapped[index] = entry.id
            active_marker = "*" if entry.id in branch_ids else " "
            leaf_marker = "  [leaf]" if entry.id == manager.leaf_id else ""
            rows.append(
                (
                    f"{index}.",
                    f"{active_marker} {entry.id} [{entry.type}] {manager._entry_preview(entry)}{leaf_marker}",
                )
            )
        ui.print_kv(rows, title="Session tree")
        if not argument:
            ui.info("Use /tree <number|entry-id> to select a branch point and continue from it.")
            return "handled", None
        target_id = mapped.get(int(argument)) if argument.isdigit() and int(argument) in mapped else None
        if target_id is None:
            target_id = argument if argument in manager.index.entries and not manager.index.entries[argument].is_leaf_marker else None
        if target_id is None:
            ui.warn(f"Unknown tree entry {argument!r}.")
            return "handled", None
        try:
            plan = manager.tree_navigation_plan(target_id)
        except SessionError as exc:
            ui.warn(str(exc))
            return "handled", None
        summarize = False
        if plan.abandoned_entry_ids:
            summarize = _ask_summarize_branch(ui, len(plan.abandoned_entry_ids))
        result = agent.navigate_tree(target_id, summarize=summarize)
        if not result.ok:
            ui.warn(result.message or "Navigation did not complete.")
            return "handled", None
        ui.info(result.message)
        if result.editor_text is not None:
            return "edit", result.editor_text
        return "handled", None

    if command == "/init":
        manager = _repository_manager_for_command(agent, ui)
        if manager is None:
            return "handled", None
        result = manager.initialize()
        _report_repository_mapping(ui, result, initialized=True)
        return "handled", None

    if command == "/map":
        manager = _repository_manager_for_command(agent, ui)
        if manager is None:
            return "handled", None
        subcommand = argument.strip().lower()
        if subcommand in {"", "all", "refresh-all"}:
            result = manager.map()
            _report_repository_mapping(ui, result)
        elif subcommand == "status":
            _show_repository_status(agent, ui, manager)
        elif subcommand == "refresh":
            result = manager.refresh()
            _report_repository_mapping(ui, result)
        else:
            ui.warn("Usage: /map [status|refresh]")
        return "handled", None

    if command == "/model":
        if not argument:
            ui.info(
                f"Model: {agent.config.model}  ·  provider: {agent.config.provider}  ·  "
                f"endpoint: {agent.config.base_url}"
            )
            _show_models(agent, ui)
            _choose_model(agent, ui)
        else:
            _select_model(agent, ui, argument.split()[0])
        return "handled", None

    if command == "/approval":
        value = argument.lower()
        if not value:
            ui.info(f"Approval policy: {agent.permissions.policy}")
        elif value in {"ask", "auto"}:
            agent.permissions.set_policy(value)
            if value == "auto":
                ui.warn("Auto-approve is ON: edits and shell commands will run without asking.")
            else:
                ui.info("Approval policy set to ask.")
        else:
            ui.warn("Usage: /approval [ask|auto]")
        return "handled", None

    registry = _prompt_template_registry(agent)
    if registry is not None:
        try:
            template = registry.get(command.lstrip("/"))
        except Exception:
            template = None
        if template is not None:
            try:
                prompt = template.expand(argument)
            except Exception as exc:
                ui.warn(f"Could not expand prompt template {template.name!r}: {exc}")
                return "handled", None
            if not str(prompt).strip():
                ui.warn(f"Prompt template `{template.name}` expanded to an empty prompt.")
                return "handled", None
            ui.info(f"Expanded prompt template `{template.name}` from {template.display_path}.")
            return "send", prompt

    ui.warn(f"Unknown command: {command}. Type /help to see available commands.")
    return "handled", None


def build_prompt_style() -> Style:
    """Prompt-toolkit style for the interactive REPL."""
    return Style.from_dict(
        {
            "prompt": "bold #FFB000",
            "prompt.plan": "bold #E69A32",
            "toolbar": "bg:#0B0B0B #85816F",
            "bottom-toolbar": "bg:#0B0B0B #85816F",
        }
    )


def run_repl(
    agent: Agent, ui: RichUI, *, update_service: UpdateService | None = None
) -> int:
    """Run the interactive prompt until the user exits."""
    history_path = default_history_path()
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    try:
        history = FileHistory(str(history_path))
    except Exception:
        history = None

    style = build_prompt_style()

    def toolbar() -> FormattedText:
        parts = [
            "PLAN" if agent.plan_mode else "ACT",
            agent.config.model,
            f"approval {agent.permissions.policy}",
            f"todos {agent.plan.progress}",
        ]
        manager = getattr(agent, "session_manager", None)
        leaf_id = getattr(manager, "leaf_id", None)
        if isinstance(leaf_id, str) and leaf_id:
            parts.append(f"branch {leaf_id[-6:]}")
        context = getattr(agent, "context", None)
        tokens = getattr(context, "last_estimated_tokens", 0)
        if isinstance(tokens, int) and tokens > 0:
            parts.append(f"ctx ~{tokens:,}")
        return FormattedText([("class:toolbar", "  " + "  |  ".join(parts) + "  ")])

    session: PromptSession[str] = PromptSession(
        history=history,
        auto_suggest=AutoSuggestFromHistory(),
        style=style,
        bottom_toolbar=toolbar,
        enable_history_search=True,
    )

    ctrl_c_count = 0
    pending_input: str | None = None
    while True:
        if update_service is not None:
            try:
                update_service.poll_notification()
            except Exception:
                pass
        prompt_style = "class:prompt.plan" if agent.plan_mode else "class:prompt"
        prompt_kwargs: dict[str, Any] = {}
        if pending_input is not None:
            prompt_kwargs["default"] = pending_input
            pending_input = None
        try:
            raw = session.prompt(FormattedText([(prompt_style, "pico > ")]), **prompt_kwargs)
        except KeyboardInterrupt:
            ctrl_c_count += 1
            if ctrl_c_count >= 2:
                ui.info("Bye.")
                return 0
            ui.warn("Press Ctrl+C again or type /exit to quit.")
            continue
        except EOFError:
            ui.info("Bye.")
            return 0

        ctrl_c_count = 0
        text = raw.strip()
        if not text:
            continue

        if text.startswith("/"):
            action, prompt = _handle_command(
                agent, ui, text, update_service=update_service
            )
            if action == "exit":
                ui.info("Bye.")
                return 0
            if action == "edit":
                pending_input = prompt or ""
                continue
            if action == "send" and prompt:
                _run_turn(agent, ui, prompt)
            continue

        _run_turn(agent, ui, text)
