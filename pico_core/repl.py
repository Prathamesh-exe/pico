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
from .errors import LLMError
from .ui import RichUI

HELP_ROWS: list[tuple[str, str]] = [
    ("/help", "Show this help"),
    ("/plan", "Toggle read-only Plan mode"),
    ("/plan on|off", "Enable or disable Plan mode"),
    ("/plan <task>", "Enter Plan mode and run <task>"),
    ("/act", "Switch to Act mode"),
    ("/todos", "Show the current todo list"),
    ("/status", "Show model, mode, context, and approval info"),
    ("/clear", "Clear conversation, todos, and session grants"),
    ("/model [id]", "Show or switch the model ID"),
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
        rows = [
            ("model", agent.config.model),
            ("provider", agent.config.provider),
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
            ui.info(f"Model: {agent.config.model}  ({agent.config.provider})")
        else:
            agent.config.model = argument.split()[0]
            ui.info(f"Model set to {agent.config.model}. Use /clear to start a fresh session.")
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
