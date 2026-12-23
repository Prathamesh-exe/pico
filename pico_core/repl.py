"""Interactive terminal chat loop (prompt_toolkit + Rich)."""

from __future__ import annotations

import os
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style

from .agent import Agent
from .config import (
    PROVIDER_PRESETS,
    apply_provider_preset,
    find_model_provider,
    model_option,
    normalize_provider,
    provider_preset,
    resolve_api_key,
)
from .errors import ConfigError, LLMError
from .llm import create_provider
from .ui import RichUI

HELP_ROWS: list[tuple[str, str]] = [
    ("/help", "Show this help"),
    ("/providers [name|number]", "List providers or switch provider"),
    ("/models [number|id|provider]", "List models or select model options"),
    ("/model [number|id]", "Show or switch the current model"),
    ("/apikey [key|clear]", "Show or set the provider API key for this session"),
    ("/plan", "Toggle read-only Plan mode"),
    ("/plan on|off", "Enable or disable Plan mode"),
    ("/plan <task>", "Enter Plan mode and run <task>"),
    ("/act", "Switch to Act mode"),
    ("/todos", "Show the current todo list"),
    ("/status", "Show model, mode, context, and approval info"),
    ("/clear", "Clear conversation, todos, and session grants"),
    ("/approval [ask|auto]", "Show or change the approval policy"),
    ("/exit, /quit", "Leave Pico (Ctrl+D also works)"),
]


def default_history_path() -> Path:
    override = os.environ.get("PICO_HISTORY")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "pico" / "history"


def _run_turn(agent: Agent, ui: RichUI, text: str) -> None:
    if agent.config.resolved_api_key() is None:
        preset = provider_preset(agent.config.provider)
        ui.warn(
            f"No API key for {preset.label} ({agent.config.provider}). "
            "Use /apikey <key> to set it or /providers to switch."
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


def _show_providers(agent: Agent, ui: RichUI) -> None:
    rows: list[tuple[str, str]] = []
    for index, (name, preset) in enumerate(PROVIDER_PRESETS.items(), 1):
        current = "  ·  current" if name == agent.config.provider else ""
        rows.append(
            (
                f"{index}.",
                f"{name}  ·  {preset.label}  ·  default {preset.default_model}{current}",
            )
        )
    ui.print_kv(rows, title="Providers")
    ui.info("Choose a number or use /providers <name|number>.")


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
    index = _ask_choice(
        ui,
        f"Choose provider [1-{len(PROVIDER_PRESETS)}, Enter to cancel]: ",
        len(PROVIDER_PRESETS),
    )
    if index is not None:
        _switch_provider(agent, ui, str(index))


def _choose_model(agent: Agent, ui: RichUI) -> None:
    preset = provider_preset(agent.config.provider)
    index = _ask_choice(
        ui,
        f"Choose model [1-{len(preset.models)}, Enter to cancel]: ",
        len(preset.models),
    )
    if index is not None:
        _select_model(agent, ui, str(index))


def _show_models(agent: Agent, ui: RichUI, provider: str | None = None) -> None:
    try:
        preset = provider_preset(provider or agent.config.provider)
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
    if raw.isdigit():
        names = list(PROVIDER_PRESETS)
        index = int(raw)
        if not 1 <= index <= len(names):
            ui.warn(f"Unknown provider number {raw}. Use /providers to see options.")
            return None
        name = names[index - 1]
    else:
        name = normalize_provider(raw)
    if name not in PROVIDER_PRESETS:
        ui.warn(
            f"Unknown provider {selection!r}. Use /providers to see options: "
            f"{', '.join(PROVIDER_PRESETS)}."
        )
        return None
    preset = apply_provider_preset(agent.config, name, model=model)
    agent.config.api_key = resolve_api_key(agent.config, agent.workspace)
    try:
        new_provider = create_provider(agent.config, on_retry=ui.on_retry)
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
    if agent.config.resolved_api_key() is None:
        ui.warn(
            f"No API key for {preset.label} ({preset.name}). "
            "Use /apikey <key> to set it for this session."
        )
    return preset.name


def _select_model(agent: Agent, ui: RichUI, selector: str) -> None:
    value = selector.strip()
    preset = provider_preset(agent.config.provider)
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
        option = model_option(value, preset.name)
        if option is None:
            other_provider = find_model_provider(value)
            if other_provider is not None:
                _switch_provider(agent, ui, other_provider, model=value)
                return
            agent.config.model = value
            ui.info(f"Model set to {agent.config.model}. Use /clear to start a fresh session.")
            return
    agent.config.model = option.id
    ui.info(f"Model set to {option.id}  ·  {option.label}. Use /clear to start a fresh session.")


def _handle_command(agent: Agent, ui: RichUI, text: str) -> tuple[str, str | None]:
    """Handle a slash command.

    Returns ``("handled", None)``, ``("exit", None)``, or ``("send", prompt)``
    when the command should also start an agent turn (``/plan <task>``).
    """
    parts = text.split(maxsplit=1)
    command = parts[0].lower()
    argument = parts[1].strip() if len(parts) > 1 else ""

    if command in {"/exit", "/quit"}:
        return "exit", None

    if command == "/help":
        ui.print_kv(HELP_ROWS, title="Commands")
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
            preset = provider_preset(agent.config.provider)
            status = "set" if agent.config.resolved_api_key() else "not set"
            ui.info(
                f"API key for {preset.name} ({preset.label}): {status}  ·  "
                f"env: {agent.config.api_key_env}  ·  endpoint: {agent.config.base_url}"
            )
        elif argument.strip().lower() in {"clear", "unset", "none"}:
            agent.config.api_key = None
            ui.info(f"API key cleared for {agent.config.provider}.")
        else:
            value = argument.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1].strip()
            if not value:
                ui.warn("API key cannot be empty. Use /apikey <key> or /apikey clear.")
            else:
                agent.config.api_key = value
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
        if not first.isdigit() and provider_name in PROVIDER_PRESETS:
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
        api_key_status = "set" if agent.config.resolved_api_key() else "missing"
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


def run_repl(agent: Agent, ui: RichUI) -> int:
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
        return FormattedText([("class:toolbar", "  " + "  |  ".join(parts) + "  ")])

    session: PromptSession[str] = PromptSession(
        history=history,
        auto_suggest=AutoSuggestFromHistory(),
        style=style,
        bottom_toolbar=toolbar,
        enable_history_search=True,
    )

    ctrl_c_count = 0
    while True:
        prompt_style = "class:prompt.plan" if agent.plan_mode else "class:prompt"
        try:
            raw = session.prompt(FormattedText([(prompt_style, "pico > ")]))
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
            action, prompt = _handle_command(agent, ui, text)
            if action == "exit":
                ui.info("Bye.")
                return 0
            if action == "send" and prompt:
                _run_turn(agent, ui, prompt)
            continue

        _run_turn(agent, ui, text)
