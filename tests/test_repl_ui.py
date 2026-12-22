from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from pico_core.agent import Agent
from pico_core.errors import LLMError
from pico_core.permissions import ApprovalDecision, ApprovalRequest, AutoApprover, PermissionManager
from pico_core.repl import HELP_ROWS, _handle_command, _run_turn
from pico_core.tools import build_default_registry
from pico_core.ui import RichUI
from tests.helpers import FakeProvider, FakeUI, make_config, make_response


class TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


def make_ui(*, show_reasoning: bool = True, stdin: Any = None) -> tuple[RichUI, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, color_system=None, width=110, highlight=False)
    return RichUI(console, show_reasoning=show_reasoning, stdin=stdin), buffer


def make_repl_agent(tmp_path: Path, responses: list[Any] | None = None) -> tuple[Agent, FakeProvider, FakeUI]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    provider = FakeProvider(responses or [])
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("ask", AutoApprover()),
        ui=ui,
    )
    return agent, provider, ui


# ------------------------------------------------------------------------- RichUI
def test_ui_streams_reasoning_then_text() -> None:
    ui, buffer = make_ui()
    ui.on_stream_start(1)
    ui.on_reasoning_delta("Let me ")
    ui.on_reasoning_delta("think.")
    ui.on_text_delta("Hello")
    ui.on_text_delta(" world")
    ui.on_stream_end()
    output = buffer.getvalue()
    assert "Thinking" in output
    assert "Let me think." in output
    assert "Pico" in output
    assert "Hello world" in output
    assert output.index("Let me") < output.index("Pico") < output.index("Hello")
    assert not ui._reasoning_open and not ui._text_open


def test_ui_can_hide_reasoning_and_handles_reasoning_only() -> None:
    ui, buffer = make_ui(show_reasoning=False)
    ui.on_stream_start(1)
    ui.on_reasoning_delta("secret thoughts")
    ui.on_text_delta("Visible answer")
    ui.on_stream_end()
    output = buffer.getvalue()
    assert "secret thoughts" not in output
    assert "Thinking" not in output
    assert "Visible answer" in output

    only_reasoning_ui, only_reasoning_buffer = make_ui(show_reasoning=True)
    only_reasoning_ui.on_stream_start(1)
    only_reasoning_ui.on_reasoning_delta("thinking only")
    only_reasoning_ui.on_stream_end()
    assert "thinking only" in only_reasoning_buffer.getvalue()
    assert not only_reasoning_ui._reasoning_open


def test_ui_renders_tools_retries_errors_summary_and_banner() -> None:
    ui, buffer = make_ui()
    ui.on_stream_start(1)
    ui.on_stream_end()
    ui.on_retry(1, 4, 2.0, "Model request failed (HTTP 429): slow down")
    ui.on_tool_start("read_file", {"path": "src/app.py"})
    ui.on_tool_end("read_file", True, "src/app.py · lines 1-20", 0.03)
    ui.on_tool_start("run_shell", {"command": "pytest -q"})
    ui.on_tool_end("run_shell", False, "exit 1", 1.25)
    ui.on_tool_start("update_plan", {"todos": [{"content": "a", "status": "pending"}]})
    ui.turn_summary(steps=2, elapsed=1.5, prompt_tokens=1234, completion_tokens=56, stop_reason="complete")
    ui.turn_summary(steps=1, elapsed=0.2, prompt_tokens=10, completion_tokens=0, stop_reason="cancelled")
    ui.info("some info")
    ui.warn("careful now")
    ui.error("Something broke", hint="Try this instead.")
    ui.banner(title="pico 0.1.0", subtitle="terminal coding agent", rows=[("model", "deepseek-v4.1-flash")], footer="footer text")

    output = buffer.getvalue()
    assert "Retry 1/4 in 2.0s" in output
    assert "read_file" in output and "src/app.py" in output
    assert "run_shell" in output and "pytest -q" in output
    assert "update_plan" in output and "1 item" in output
    assert "2 steps" in output and "1.5s" in output and "1,234 in / 56 out" in output
    assert "1 step" not in output  # cancelled turns do not print a token summary
    assert "some info" in output and "careful now" in output
    assert "Something broke" in output and "Try this instead." in output
    assert "pico 0.1.0" in output and "deepseek-v4.1-flash" in output and "footer text" in output


def test_ui_renders_todos_and_approvals() -> None:
    ui, buffer = make_ui()
    from pico_core.planner import Plan

    plan = Plan()
    plan.set_items(
        [
            {"content": "Done item", "status": "completed"},
            {"content": "Active item", "status": "in_progress"},
            {"content": "Later item", "status": "pending"},
        ]
    )
    ui.render_todos(plan)
    output = buffer.getvalue()
    assert "Todos" in output and "1/3 completed" in output
    assert "Done item" in output and "Active item" in output and "Later item" in output

    ui.on_todos_updated(plan)
    assert "Todos" in buffer.getvalue()

    empty_ui, empty_buffer = make_ui()
    empty_ui.render_todos(plan)
    plan.clear()
    empty_ui.render_todos(plan)
    assert "Todo list is empty." in empty_buffer.getvalue()

    request = ApprovalRequest(
        tool="edit_file",
        action="Edit app.py (1 replacement)",
        target="app.py",
        preview="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old line\n+new line\n context\n" + "\n".join(f"+line {i}" for i in range(100)),
    )
    approval_ui, approval_buffer = make_ui()
    approval_ui.render_approval(request)
    approval_output = approval_buffer.getvalue()
    assert "Approval needed" in approval_output
    assert "Edit app.py" in approval_output
    assert "app.py" in approval_output
    assert "-old line" in approval_output and "+new line" in approval_output
    assert "more lines" in approval_output  # preview truncated to 80 lines


def test_ui_prompt_approval_non_interactive_and_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    ui, buffer = make_ui(stdin=io.StringIO("y\n"))
    decision = ui.prompt_approval()
    assert decision == ApprovalDecision.DENY
    assert "stdin is not interactive" in buffer.getvalue()

    ui = make_ui(stdin=TTYBuffer())[0]
    for answers, expected in [
        (["y"], ApprovalDecision.ALLOW),
        (["YES"], ApprovalDecision.ALLOW),
        ([""], ApprovalDecision.DENY),
        (["n"], ApprovalDecision.DENY),
        (["a"], ApprovalDecision.ALLOW_SESSION),
        (["always"], ApprovalDecision.ALLOW_SESSION),
    ]:
        iterator = iter(answers)
        monkeypatch.setattr("builtins.input", lambda _prompt, it=iterator: next(it))
        assert ui.prompt_approval() == expected

    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(EOFError()))
    assert ui.prompt_approval() == ApprovalDecision.DENY

    responses = iter(["maybe", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))
    local_ui, local_buffer = make_ui(stdin=TTYBuffer())
    assert local_ui.prompt_approval() == ApprovalDecision.ALLOW
    assert "Please answer y, n, or a." in local_buffer.getvalue()


# ---------------------------------------------------------------------------- REPL
def test_repl_help_and_exit(tmp_path: Path) -> None:
    agent, _provider, ui = make_repl_agent(tmp_path)
    assert _handle_command(agent, ui, "/exit") == ("exit", None)
    assert _handle_command(agent, ui, "/quit") == ("exit", None)
    assert _handle_command(agent, ui, "/help") == ("handled", None)
    assert ui.kv_tables[-1][0] == "Commands"
    rows = ui.kv_tables[-1][1]
    assert rows == HELP_ROWS
    command_names = [name for name, _description in rows]
    for command in ("/plan", "/act", "/todos", "/status", "/clear", "/model", "/approval", "/exit"):
        assert any(
            name == command or name.startswith(command + " ") or name.startswith(command + ",")
            for name in command_names
        ), command


def test_repl_plan_commands(tmp_path: Path) -> None:
    agent, _provider, ui = make_repl_agent(tmp_path)
    assert agent.plan_mode is False

    assert _handle_command(agent, ui, "/plan") == ("handled", None)
    assert agent.plan_mode is True and agent.context.plan_mode is True
    assert "Plan mode on" in ui.infos[-1]

    assert _handle_command(agent, ui, "/plan") == ("handled", None)
    assert agent.plan_mode is False
    assert "Act mode on" in ui.infos[-1]

    assert _handle_command(agent, ui, "/plan on") == ("handled", None)
    assert agent.plan_mode is True
    assert _handle_command(agent, ui, "/plan off") == ("handled", None)
    assert agent.plan_mode is False

    assert _handle_command(agent, ui, "/act") == ("handled", None)
    assert agent.plan_mode is False

    action, prompt = _handle_command(agent, ui, "/plan  build   a parser ")
    assert action == "send" and prompt == "build   a parser"
    assert agent.plan_mode is True
    assert "Plan mode on" in ui.infos[-1]


def test_repl_todos_clear_and_status(tmp_path: Path) -> None:
    agent, provider, ui = make_repl_agent(tmp_path)
    assert _handle_command(agent, ui, "/todos") == ("handled", None)
    assert "No todos yet" in ui.infos[-1]

    agent.plan.set_items([{"content": "Do it", "status": "in_progress"}])
    assert _handle_command(agent, ui, "/todos") == ("handled", None)
    assert ui.rendered_todos[-1] == [("Do it", "in_progress")]

    agent.context.add_user("hello")
    ui.kv_tables.clear()
    assert _handle_command(agent, ui, "/status") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    table = dict(rows)
    assert title == "Status"
    assert table["model"] == "deepseek-v4.1-flash"
    assert table["provider"] == "opencode-go"
    assert table["mode"] == "ACT"
    assert "ask" in table["approvals"]
    assert table["todos"] == "0/1 completed"
    assert table["messages"] == "1"
    assert table["reasoning"] == "high"

    assert _handle_command(agent, ui, "/clear") == ("handled", None)
    assert agent.context.history == []
    assert agent.plan.total == 0
    assert provider.new_sessions == 1
    assert "cleared" in ui.infos[-1]


def test_repl_model_and_approval_commands(tmp_path: Path) -> None:
    agent, _provider, ui = make_repl_agent(tmp_path)
    assert _handle_command(agent, ui, "/model") == ("handled", None)
    assert "deepseek-v4.1-flash" in ui.infos[-1]

    assert _handle_command(agent, ui, "/model deepseek-v4.1-flash-fast") == ("handled", None)
    assert agent.config.model == "deepseek-v4.1-flash-fast"
    assert "deepseek-v4.1-flash-fast" in ui.infos[-1]

    assert _handle_command(agent, ui, "/approval") == ("handled", None)
    assert "ask" in ui.infos[-1]

    assert _handle_command(agent, ui, "/approval auto") == ("handled", None)
    assert agent.permissions.policy == "auto"
    assert "Auto-approve is ON" in ui.warnings[-1]

    assert _handle_command(agent, ui, "/approval ask") == ("handled", None)
    assert agent.permissions.policy == "ask"
    assert "ask" in ui.infos[-1]

    assert _handle_command(agent, ui, "/approval sometimes") == ("handled", None)
    assert "Usage: /approval" in ui.warnings[-1]
    assert agent.permissions.policy == "ask"

    assert _handle_command(agent, ui, "/nonsense") == ("handled", None)
    assert "Unknown command" in ui.warnings[-1]


def test_repl_run_turn_success_error_and_cancel(tmp_path: Path) -> None:
    agent, provider, ui = make_repl_agent(tmp_path, [make_response("Hello from pico", reasoning="thinking")])
    _run_turn(agent, ui, "hi")
    assert "".join(ui.text_parts) == "Hello from pico"
    assert ui.errors == []

    error_agent, _error_provider, error_ui = make_repl_agent(
        tmp_path / "second", [LLMError("boom", status_code=401, hint="check key")]
    )
    _run_turn(error_agent, error_ui, "hi")
    assert error_ui.errors == [("boom", "check key")]

    class CancelProvider(FakeProvider):
        def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
            raise KeyboardInterrupt

    workspace = tmp_path / "third"
    workspace.mkdir(parents=True, exist_ok=True)
    cancel_ui = FakeUI()
    cancel_agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=CancelProvider([]),
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=cancel_ui,
    )
    _run_turn(cancel_agent, cancel_ui, "hi")
    assert "Cancelled." in cancel_ui.warnings[-1]
