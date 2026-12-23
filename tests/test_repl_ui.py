from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from pico_core.agent import Agent
from pico_core.errors import LLMError
from pico_core.permissions import ApprovalDecision, ApprovalRequest, AutoApprover, PermissionManager
from pico_core import repl as repl_module
from pico_core.repl import HELP_ROWS, _handle_command, _run_turn, build_prompt_style, run_repl
from pico_core.tools import build_default_registry
from pico_core.ui import RichUI
from tests.helpers import FakeProvider, FakeUI, make_config, make_response


class TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


class Cp1252Buffer(io.StringIO):
    """String buffer that enforces strict cp1252 encodability like a legacy console."""

    encoding = "cp1252"

    def write(self, text: str) -> int:
        text.encode("cp1252")
        return super().write(text)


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
    assert "let me cook" in output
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
    assert "let me cook" not in output
    assert "Visible answer" in output

    only_reasoning_ui, only_reasoning_buffer = make_ui(show_reasoning=True)
    only_reasoning_ui.on_stream_start(1)
    only_reasoning_ui.on_reasoning_delta("thinking only")
    only_reasoning_ui.on_stream_end()
    assert "thinking only" in only_reasoning_buffer.getvalue()
    assert not only_reasoning_ui._reasoning_open


def test_prompt_style_is_valid() -> None:
    style = build_prompt_style()
    assert style is not None


def test_run_repl_builds_session_with_valid_style_and_exits_on_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PICO_HISTORY", str(tmp_path / "history"))
    captured: list[dict[str, Any]] = []

    class FakePromptSession:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

        def prompt(self, *args: Any, **kwargs: Any) -> str:
            raise EOFError

    monkeypatch.setattr(repl_module, "PromptSession", FakePromptSession)
    agent, _provider, ui = make_repl_agent(tmp_path)
    assert run_repl(agent, ui) == 0
    assert len(captured) == 1
    assert captured[0]["style"] is not None
    toolbar_fragments = captured[0]["bottom_toolbar"]()
    toolbar_text = "".join(fragment[1] for fragment in toolbar_fragments)
    assert "ACT" in toolbar_text
    assert "gpt-4o-mini" in toolbar_text
    assert "approval ask" in toolbar_text
    assert "todos 0/0" in toolbar_text
    assert ui.infos[-1] == "Bye."


def test_ui_falls_back_to_encodable_output_on_cp1252_terminal() -> None:
    buffer = Cp1252Buffer()
    console = Console(file=buffer, force_terminal=False, color_system=None, width=100, highlight=False)
    ui = RichUI(console, show_reasoning=True, stdin=io.StringIO())

    ui.on_stream_start(1)
    ui.on_reasoning_delta("thinking - ok")
    ui.on_text_delta("caf\u00e9 \u2014 \u65e5\u672c\u8a9e \U0001f680 done")
    ui.on_stream_end()
    ui.on_retry(1, 3, 0.5, "limit \u2192 wait")
    ui.on_tool_start("read_file", {"path": "caf\u00e9/\u65e5\u672c\u8a9e.txt"})
    ui.on_tool_end("read_file", True, "caf\u00e9 \u2014 \u65e5\u672c\u8a9e.txt", 0.01)
    ui.on_tool_end("read_file", False, "fail \u21b3 \u65e5\u672c\u8a9e", 0.01)

    from pico_core.planner import Plan

    plan = Plan()
    plan.set_items(
        [
            {"content": "Do \u65e5\u672c\u8a9e task", "status": "completed"},
            {"content": "Next \u2014 step", "status": "in_progress"},
        ]
    )
    ui.render_todos(plan)
    ui.render_approval(
        ApprovalRequest(
            tool="edit_file",
            action="Edit \u65e5\u672c\u8a9e.txt",
            target="\u65e5\u672c\u8a9e.txt",
            preview="--- a/\u65e5\u672c\u8a9e\n+++ b/\u65e5\u672c\u8a9e\n-old \u2192 new\n+new \u2713",
        )
    )
    ui.banner(
        title="pico 0.1.0",
        subtitle="\u65e5\u672c\u8a9e",
        rows=[("model", "deepseek \u2014 \u65e5\u672c\u8a9e")],
        footer="footer \u2192",
    )
    ui.print_kv([("workspace", "C:\\work\\\u65e5\u672c\u8a9e")], title="Status")
    ui.info("info \u65e5\u672c\u8a9e")
    ui.warn("warn \u21b3")
    ui.error("Unexpected: \u21b3 character", hint="hint \u2192")
    ui.turn_summary(steps=2, elapsed=1.0, prompt_tokens=10, completion_tokens=5, stop_reason="complete")

    output = buffer.getvalue()
    output.encode("cp1252")  # every character written is encodable
    assert "Pico" in output and "done" in output
    assert "Retry 1/3" in output
    assert "->" in output  # arrow fallback
    assert "\u2713" not in output  # checkmark fallback
    assert "Todos" in output and "Approval needed" in output
    assert "Error" in output and "Unexpected" in output
    assert "2 steps" in output


def test_ui_renders_tools_retries_errors_summary_and_banner() -> None:
    ui, buffer = make_ui()
    ui.on_stream_start(1)
    ui.on_stream_end()
    ui.on_retry(1, 4, 2.0, "Model request failed (HTTP 429): slow down")
    ui.on_tool_start("read_file", {"path": "src/app.py"})
    ui.on_tool_end("read_file", True, "src/app.py · lines 1-20", 0.03)
    ui.on_tool_start("run_shell", {"command": "pytest -q"})
    ui.on_tool_end("run_shell", False, "exit 1", 1.25)
    ui.on_tool_start("web_search", {"query": "python asyncio docs"})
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
    assert "web_search" in output and "python asyncio docs" in output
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
    assert table["model"] == "gpt-4o-mini"
    assert table["provider"] == "openai"
    assert table["mode"] == "ACT"
    assert "ask" in table["approvals"]
    assert table["todos"] == "0/1 completed"
    assert table["messages"] == "1"
    assert table["reasoning"] == "default"

    assert _handle_command(agent, ui, "/clear") == ("handled", None)
    assert agent.context.history == []
    assert agent.plan.total == 0
    assert provider.new_sessions == 1
    assert "cleared" in ui.infos[-1]


def test_repl_model_and_approval_commands(tmp_path: Path) -> None:
    agent, _provider, ui = make_repl_agent(tmp_path)
    assert _handle_command(agent, ui, "/model") == ("handled", None)
    assert "gpt-4o-mini" in ui.infos[-2]

    assert _handle_command(agent, ui, "/model custom-model") == ("handled", None)
    assert agent.config.model == "custom-model"
    assert "custom-model" in ui.infos[-1]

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


def test_repl_models_and_providers_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    agent, _provider, ui = make_repl_agent(tmp_path)

    assert _handle_command(agent, ui, "/providers") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Providers"
    assert len(rows) == 4
    assert "current" in rows[0][1]

    assert _handle_command(agent, ui, "/models") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Models · openai"
    assert len(rows) == 5
    assert "gpt-4o-mini" in rows[0][1] and "current" in rows[0][1]
    assert "o3" in rows[4][1]

    assert _handle_command(agent, ui, "/models 2") == ("handled", None)
    assert agent.config.model == "gpt-4o"
    assert "gpt-4o" in ui.infos[-1]

    assert _handle_command(agent, ui, "/providers anthropic") == ("handled", None)
    assert agent.config.provider == "anthropic"
    assert agent.config.model == "claude-3-haiku-20240307"
    assert agent.config.base_url == "https://api.anthropic.com/v1"
    assert agent.config.api_key_env == "ANTHROPIC_API_KEY"
    assert agent.config.resolved_api_key() == "test-anthropic"
    assert agent.provider.provider_label == "Anthropic-compatible"

    title, rows = ui.kv_tables[-1]
    assert title == "Models · anthropic"
    assert len(rows) == 5

    assert _handle_command(agent, ui, "/models 5") == ("handled", None)
    assert agent.config.model == "claude-sonnet-4-20250514"

    assert _handle_command(agent, ui, "/models openai 3") == ("handled", None)
    assert agent.config.provider == "openai"
    assert agent.config.model == "gpt-4.1-mini"

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    assert _handle_command(agent, ui, "/providers openrouter") == ("handled", None)
    assert agent.config.provider == "openrouter"
    assert agent.config.model == "meta-llama/llama-3.1-8b-instruct"
    assert agent.config.base_url == "https://openrouter.ai/api/v1"
    assert agent.config.resolved_api_key() == "test-openrouter"
    assert agent.provider.provider_label == "OpenRouter"
    title, rows = ui.kv_tables[-1]
    assert title == "Models · openrouter"
    assert len(rows) == 5

    monkeypatch.setenv("OPENCODE_API_KEY", "test-opencode")
    assert _handle_command(agent, ui, "/providers opencode-go") == ("handled", None)
    assert agent.config.provider == "opencode-go"
    assert agent.config.model == "deepseek-v4.1-flash"
    assert agent.config.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert agent.config.resolved_api_key() == "test-opencode"
    title, rows = ui.kv_tables[-1]
    assert title == "Models · opencode-go"
    assert len(rows) == 3

    assert _handle_command(agent, ui, "/providers 9") == ("handled", None)
    assert "Unknown provider number" in ui.warnings[-1]


def test_repl_apikey_command_and_missing_key_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent, provider, ui = make_repl_agent(tmp_path)
    agent.config.api_key = None

    assert _handle_command(agent, ui, "/apikey") == ("handled", None)
    assert "not set" in ui.infos[-1]

    _run_turn(agent, ui, "hello")
    assert "No API key for OpenAI-compatible" in ui.warnings[-1]
    assert "/apikey <key>" in ui.warnings[-1]
    assert provider.calls == []

    assert _handle_command(agent, ui, "/apikey sk-test-secret") == ("handled", None)
    assert agent.config.api_key == "sk-test-secret"
    assert "updated for openai" in ui.infos[-1]
    assert "sk-test-secret" not in ui.infos[-1]

    assert _handle_command(agent, ui, "/apikey") == ("handled", None)
    assert "set" in ui.infos[-1]

    assert _handle_command(agent, ui, "/apikey clear") == ("handled", None)
    assert agent.config.api_key is None
    assert "cleared" in ui.infos[-1]

    assert _handle_command(agent, ui, "/status") == ("handled", None)
    assert dict(ui.kv_tables[-1][1])["api_key"] == "OPENAI_API_KEY (missing)"


def test_repl_providers_and_models_prompt_for_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    agent, _provider, ui = make_repl_agent(tmp_path)

    ui.prompt_choice = lambda prompt: "2"  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/providers") == ("handled", None)
    assert agent.config.provider == "anthropic"
    assert agent.config.model == "claude-3-haiku-20240307"

    ui.prompt_choice = lambda prompt: "4"  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/models") == ("handled", None)
    assert agent.config.model == "claude-3-7-sonnet-latest"

    ui.prompt_choice = lambda prompt: "2"  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/model") == ("handled", None)
    assert agent.config.model == "claude-3-5-haiku-latest"

    ui.prompt_choice = lambda prompt: ""  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/providers") == ("handled", None)
    assert agent.config.provider == "anthropic"

    choices = iter(["9", "1"])
    ui.prompt_choice = lambda prompt: next(choices)  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/models") == ("handled", None)
    assert agent.config.model == "claude-3-haiku-20240307"
    assert "Choose a number from 1 to 5" in ui.warnings[-1]
